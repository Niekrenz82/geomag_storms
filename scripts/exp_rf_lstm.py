"""EQRN experiment 'rf_lstm': random-forest threshold + LSTM for the GPD tail parameters.

Step 1  threshold u(x) = Q_x(0.8) from a quantile regression forest on the flattened 7-day windows.
Step 2  an LSTM reads the same 7-day windows and outputs the GPD parameters (sigma(x), xi(x)) of the
        exceedances z = y - u(x) > 0.
Step 3  extreme quantiles from the GPD extrapolation formula: Q(tau) = u + sigma/xi * [((1-0.8)/(1-tau))^xi - 1].

Run from the repository root:  uv run python scripts/exp_rf_lstm.py
Writes results/experiments/rf_lstm/ (val predictions + config).
"""

import numpy as np
import torch
from quantile_forest import RandomForestQuantileRegressor
from torch import nn

from geomag.evt import XI_SCALE, XI_SHIFT, gpd_nll_torch, tail_quantile
from geomag.experiment import TAU0, TAUS, load_windows, pinball_loss, save_predictions, set_seed, train

NAME = "rf_lstm"
N_TREES = 500
MAX_FEATURES = 1 / 3              # share of the 49 features tried at each split (usual regression-forest choice)
LEAF_GRID = [5, 10, 20, 50]       # min_samples_leaf candidates, chosen by pinball loss on 'stop'
HIDDEN = 8                        # small LSTM: only a few hundred exceedances to learn from
LR, BATCH, WEIGHT_DECAY, PATIENCE = 1e-3, 64, 1e-5, 30
NU_EPS = 1e-3

set_seed(1)
data = load_windows()
fit, stop, val = data["fit"], data["stop"], data["val"]


# ---------------------------------------------------------------- step 1: forest threshold
def table(part):
    """Flatten each window (7 days x 7 covariates) into one row of 49 features."""
    return part["X"].reshape(len(part["X"]), -1).numpy()


X_fit, X_stop, X_val = table(fit), table(stop), table(val)
y_fit, y_stop, y_val = fit["y"].numpy(), stop["y"].numpy(), val["y"].numpy()

# max_samples_leaf=None keeps all training targets in each leaf (the classic quantile regression forest);
# the package default (1) would keep only one random target per leaf.
forests, stop_loss = {}, {}
for leaf in LEAF_GRID:
    rf = RandomForestQuantileRegressor(n_estimators=N_TREES, min_samples_leaf=leaf, max_samples_leaf=None,
                                       max_features=MAX_FEATURES, random_state=1, n_jobs=4)
    rf.fit(X_fit, y_fit)
    u = rf.predict(X_stop, quantiles=TAU0)
    forests[leaf] = rf
    stop_loss[leaf] = pinball_loss(torch.tensor(u), torch.tensor(y_stop), TAU0).item()
    print(f"min_samples_leaf {leaf:3d}: stop pinball(0.8) {stop_loss[leaf]:.3f} nT")
best_leaf = min(stop_loss, key=stop_loss.get)
rf = forests[best_leaf]
print(f"chosen min_samples_leaf = {best_leaf}")

# Thresholds. On the fit rows the forest has seen y itself, so in-sample predictions are too close to y.
# Out-of-bag (oob_score=True): each fit row is predicted only by the trees whose bootstrap sample left it out.
u_fit = rf.predict(X_fit, quantiles=TAU0, oob_score=True)
u_fit_insample = rf.predict(X_fit, quantiles=TAU0)
u_stop = rf.predict(X_stop, quantiles=TAU0)
u_val = rf.predict(X_val, quantiles=TAU0)
for name, u, y in [("fit in-sample", u_fit_insample, y_fit), ("fit OOB", u_fit, y_fit),
                   ("stop", u_stop, y_stop), ("val", u_val, y_val)]:
    print(f"share of y > u ({name:13s}): {np.mean(y > u):.3f}   (target {1 - TAU0:.1f})")


# ---------------------------------------------------------------- step 2: LSTM for the GPD parameters
def exceedances(part, u):
    """Windows whose target lies above the threshold, and their excesses z = y - u > 0."""
    z = part["y"].numpy() - u
    keep = z > 0
    return part["X"][keep], torch.tensor(z[keep], dtype=torch.float32)


Xz_fit, z_fit = exceedances(fit, u_fit)
Xz_stop, z_stop = exceedances(stop, u_stop)
z_scale = z_fit.std().item()   # nu is predicted in units of this scale, so the raw outputs start near 1
print(f"exceedances: fit {len(z_fit)}, stop {len(z_stop)}; std of z on fit {z_scale:.1f} nT")


class LSTMGPD(nn.Module):
    """LSTM over the 7-day window; its last hidden state -> (sigma, xi) of the GPD."""

    def __init__(self, n_in, hidden):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_in, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        raw_nu, a = self.head(h[-1]).unbind(-1)
        xi = XI_SCALE * torch.tanh(a) + XI_SHIFT                           # bounded shape in (-0.5, 0.7)
        nu = nn.functional.softplus(raw_nu) * z_scale + NU_EPS             # nu = sigma (xi + 1) > 0
        sigma = nu / (xi + 1)                                              # orthogonal parametrisation
        return torch.stack([sigma, xi], -1)


def gpd_loss(out, z):
    return gpd_nll_torch(z, out[:, 0], out[:, 1])


gpd_net = LSTMGPD(fit["X"].shape[-1], HIDDEN)
best = train(gpd_net, gpd_loss, Xz_fit, z_fit, Xz_stop, z_stop, lr=LR, batch=BATCH, max_epochs=500,
             patience=PATIENCE, weight_decay=WEIGHT_DECAY)
print(f"best stop GPD NLL {best:.4f}")


# ---------------------------------------------------------------- step 3: quantiles on val
with torch.no_grad():
    sigma_val, xi_val = gpd_net(val["X"]).numpy().T
quantiles = np.column_stack([u_val if t == TAU0 else tail_quantile(t, u_val, sigma_val, xi_val, TAU0)
                             for t in TAUS])
print(f"val xi: min {xi_val.min():.3f}, median {np.median(xi_val):.3f}, max {xi_val.max():.3f}")
print(f"val sigma: min {sigma_val.min():.1f}, median {np.median(sigma_val):.1f}, max {sigma_val.max():.1f} nT")

config = {"threshold": "RandomForestQuantileRegressor on flattened 7x7 windows, OOB thresholds on fit",
          "n_estimators": N_TREES, "max_features": MAX_FEATURES, "max_samples_leaf": None,
          "min_samples_leaf": best_leaf, "stop_pinball_by_leaf": stop_loss,
          "gpd_net": "LSTM -> Linear(2) -> (nu, xi), sigma = nu / (xi + 1)", "hidden": HIDDEN, "lr": LR,
          "batch": BATCH, "weight_decay": WEIGHT_DECAY, "patience": PATIENCE, "z_scale": z_scale,
          "n_exceed_fit": len(z_fit), "n_exceed_stop": len(z_stop), "stop_gpd_nll": best,
          "val_xi_range": [float(xi_val.min()), float(xi_val.max())], "seed": 1}
print("saved to", save_predictions(NAME, val["dates"], y_val, quantiles, config))
