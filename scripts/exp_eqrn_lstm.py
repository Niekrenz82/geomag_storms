"""EQRN with two LSTMs: one for the threshold u(x), one for the GPD tail parameters sigma(x), xi(x).

Step 1  LSTM on the 7-day windows, pinball loss at tau0 = 0.8  ->  u(x) = Q_x(0.8)
Step 2  second LSTM on the windows whose target exceeds u(x), GPD likelihood of z = y - u(x)  ->  sigma(x), xi(x)
Step 3  extreme quantiles from the GPD extrapolation formula  Q_x(tau) = u + sigma/xi [((1-tau0)/(1-tau))^xi - 1]

Run from the repository root:  uv run python scripts/exp_eqrn_lstm.py
Writes results/experiments/eqrn_lstm/ (val predictions + config).
"""

import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus

from geomag.evt import XI_SCALE, XI_SHIFT, gpd_nll_torch, tail_quantile
from geomag.experiment import TAU0, TAUS, load_windows, pinball_loss, save_predictions, set_seed, train

NAME = "eqrn_lstm"
HIDDEN_U = 16            # LSTM size of the threshold model
GPD_HIDDEN_GRID = [4, 8]  # LSTM sizes tried for the GPD model; the one with the lowest 'stop' NLL is kept
WEIGHT_DECAY_GPD = 1e-5
set_seed(1)

data = load_windows()
fit, stop, val = data["fit"], data["stop"], data["val"]
n_in = fit["X"].shape[-1]
print(f"windows: fit {len(fit['y'])}, stop {len(stop['y'])}, val {len(val['y'])}")


# ---------------------------------------------------------------- step 1: threshold model u(x)
class LSTMThreshold(nn.Module):
    """LSTM reads the 7 days; the last hidden state -> one number. Output is rescaled to nT inside the model
    (the network itself works on y standardised with the fit mean / std, which keeps its outputs near 0)."""

    def __init__(self, n_in, hidden, y_mean, y_std):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
        self.y_mean, self.y_std = y_mean, y_std

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(-1) * self.y_std + self.y_mean   # u in nT


y_mean, y_std = fit["y"].mean().item(), fit["y"].std().item()
u_model = LSTMThreshold(n_in, HIDDEN_U, y_mean, y_std)
# Loss in standardised units (divide by y_std) so the learning rate behaves as for a standardised target.
u_loss = lambda q, y: pinball_loss(q, y, TAU0) / y_std
best_u = train(u_model, u_loss, fit["X"], fit["y"], stop["X"], stop["y"])

with torch.no_grad():
    u_hat = {part: u_model(data[part]["X"]) for part in ["fit", "stop", "val"]}
for part in ["fit", "stop", "val"]:
    print(f"threshold  {part:4s}: pinball {pinball_loss(u_hat[part], data[part]['y'], TAU0).item():.3f} nT, "
          f"share y > u {(data[part]['y'] > u_hat[part]).float().mean().item():.3f} (target {1 - TAU0:.1f})")


# ---------------------------------------------------------------- step 2: exceedances z = y - u(x) > 0
def exceedances(part):
    """Windows of a part whose target lies above the predicted threshold, and their excess z."""
    keep = data[part]["y"] > u_hat[part]
    return data[part]["X"][keep], (data[part]["y"] - u_hat[part])[keep]


X_exc, z_exc = exceedances("fit")      # in-sample threshold predictions (the paper uses out-of-fold ones)
X_exc_stop, z_exc_stop = exceedances("stop")
z_scale = z_exc.std().item()           # scale for nu, so the network output starts in the right range
print(f"exceedances: fit {len(z_exc)}, stop {len(z_exc_stop)}, std of z (fit) {z_scale:.1f} nT")


class LSTMGPD(nn.Module):
    """LSTM -> Linear(2) = (raw_nu, a).  xi = 0.6 tanh(a) + 0.1,  nu = z_scale * (softplus(raw_nu) + eps),
    sigma = nu / (xi + 1)  (orthogonal parametrisation of the paper: nu and xi are less correlated than
    sigma and xi, which makes the fit more stable). Returns a (batch, 2) tensor of (sigma, xi)."""

    def __init__(self, n_in, hidden, z_scale):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)
        self.z_scale = z_scale

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        raw_nu, a = self.head(h[-1]).unbind(-1)
        xi = XI_SCALE * torch.tanh(a) + XI_SHIFT
        nu = self.z_scale * (softplus(raw_nu) + 1e-4)
        return torch.stack([nu / (xi + 1), xi], dim=-1)


gpd_loss = lambda out, z: gpd_nll_torch(z, out[:, 0], out[:, 1])

# Light tuning on 'stop': train one GPD network per hidden size, keep the best early-stopping NLL.
results = {}
for hidden in GPD_HIDDEN_GRID:
    set_seed(1)
    model = LSTMGPD(n_in, hidden, z_scale)
    nll = train(model, gpd_loss, X_exc, z_exc, X_exc_stop, z_exc_stop, batch=64, max_epochs=500,
                patience=30, weight_decay=WEIGHT_DECAY_GPD)
    results[hidden] = (nll, model)
    print(f"GPD LSTM hidden {hidden}: stop NLL {nll:.4f}")
best_hidden = min(results, key=lambda h: results[h][0])
gpd_model = results[best_hidden][1]

# Reference: one constant GPD (same sigma, xi for every day), fitted on the same fit exceedances.
const_param = torch.zeros(2, requires_grad=True)   # (log sigma, a)
opt = torch.optim.Adam([const_param], lr=0.05)
for _ in range(2000):
    sig, xi_c = z_scale * torch.exp(const_param[0]), XI_SCALE * torch.tanh(const_param[1]) + XI_SHIFT
    loss = gpd_nll_torch(z_exc, sig.expand_as(z_exc), xi_c.expand_as(z_exc))
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    nll_const_stop = gpd_nll_torch(z_exc_stop, sig.expand_as(z_exc_stop), xi_c.expand_as(z_exc_stop)).item()
print(f"constant GPD: sigma {sig.item():.1f}, xi {xi_c.item():.3f}, stop NLL {nll_const_stop:.4f} "
      f"(LSTM GPD, hidden {best_hidden}: {results[best_hidden][0]:.4f})")


# ---------------------------------------------------------------- step 3: quantiles on val
with torch.no_grad():
    sigma_val, xi_val = gpd_model(val["X"]).unbind(-1)
u_val, sigma_val, xi_val = u_hat["val"].numpy(), sigma_val.numpy(), xi_val.numpy()
quantiles = np.column_stack([u_val if tau == TAU0 else tail_quantile(tau, u_val, sigma_val, xi_val, TAU0)
                             for tau in TAUS])
print(f"val xi: min {xi_val.min():.3f}, median {np.median(xi_val):.3f}, max {xi_val.max():.3f}; "
      f"sigma: min {sigma_val.min():.1f}, median {np.median(sigma_val):.1f}, max {sigma_val.max():.1f} nT")

config = {"model": "EQRN, LSTM threshold + LSTM GPD", "tau0": TAU0, "seq_len": int(fit["X"].shape[1]),
          "threshold": {"hidden": HIDDEN_U, "lr": 1e-3, "batch": 256, "patience": 20, "stop_pinball_std": best_u},
          "gpd": {"hidden_grid": GPD_HIDDEN_GRID, "hidden_chosen": best_hidden, "lr": 1e-3, "batch": 64,
                  "patience": 30, "weight_decay": WEIGHT_DECAY_GPD, "z_scale": z_scale,
                  "stop_nll": {h: r[0] for h, r in results.items()}, "stop_nll_constant_gpd": nll_const_stop,
                  "n_exceedances_fit": len(z_exc), "n_exceedances_stop": len(z_exc_stop)},
          "val_xi_range": [float(xi_val.min()), float(xi_val.max())], "seed": 1}
print("saved to", save_predictions(NAME, val["dates"], val["y"].numpy(), quantiles, config))
