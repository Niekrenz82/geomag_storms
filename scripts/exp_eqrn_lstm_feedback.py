"""Experiment eqrn_lstm_feedback: EQRN with LSTMs that also sees its own previous-day forecast.

EQRN (Pasche & Engelke, 2024) in two steps:
  1. threshold network  u(x) = Q_x(tau0), tau0 = 0.8, trained with the pinball loss;
  2. GPD network        sigma(x), xi(x), trained on the exceedances z = y - u(x) > 0 with the GPD likelihood.
Extreme quantiles come from the GPD extrapolation formula Q_x(tau) = u + sigma/xi [((1-tau0)/(1-tau))^xi - 1].

Feedback idea (two passes):
  pass 1  plain EQRN-LSTM on the 7 covariates; predict for every window (fit, stop, val).
  pass 2  add three daily features built from pass 1's forecast made YESTERDAY (which targeted today):
            fb_u       u_{t-1}             yesterday's predicted threshold for today
            fb_q99     Q_{t-1}(0.99)       yesterday's predicted 99% quantile for today
            fb_surp    storm_today_t - u_{t-1}   how much today's storm beat yesterday's forecast
          and retrain both networks on the 7 + 3 inputs. Only pass 2 is saved.

Run from the repository root:  uv run python scripts/exp_eqrn_lstm_feedback.py
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from geomag.data import COVARIATES, TARGET
from geomag.evt import XI_SCALE, XI_SHIFT, gpd_nll_torch, tail_quantile
from geomag.experiment import (TAU0, TAUS, VAL_START, load_daily, load_windows, pinball_loss,
                               save_predictions, set_seed, train)

NAME = "eqrn_lstm_feedback"
HIDDEN_U, HIDDEN_GPD = 16, 8     # LSTM sizes: threshold net, GPD net (the GPD net sees only a few hundred points)
WD_GPD = 1e-5                    # small weight decay for the GPD net
NU_EPS = 1e-3
PARTS = ["fit", "stop", "val"]


# ---------------------------------------------------------------- models
class LSTMNet(nn.Module):
    """LSTM over the 7-day window; its last hidden state goes through a linear layer with n_out outputs."""

    def __init__(self, n_in, hidden, n_out):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):                      # x: (batch, 7, n_in)
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(-1)    # (batch,) if n_out == 1 else (batch, n_out)


def gpd_params(out, z_scale):
    """Network output (raw_nu, a) -> (sigma, xi). Orthogonal parametrisation: nu = sigma (xi + 1)."""
    xi = XI_SCALE * torch.tanh(out[:, 1]) + XI_SHIFT                 # xi in (-0.5, 0.7), as in evt.py
    nu = (nn.functional.softplus(out[:, 0]) + NU_EPS) * z_scale      # scaled by std(z) so raw outputs are O(1)
    return nu / (xi + 1), xi


# ---------------------------------------------------------------- one EQRN fit (threshold + GPD)
def fit_eqrn(data, label):
    """Train both networks on data['fit'] (early stopping on data['stop']); return predictions for every part.

    Returns {part: {"u": array, "sigma": array, "xi": array, "q": array (n, len(TAUS))}}, all in nT.
    """
    set_seed(1)
    n_in = data["fit"]["X"].shape[-1]

    # Step 1: threshold u(x) = Q_x(0.8). Targets standardised with the fit-part mean / std for stable training.
    y_mean, y_std = data["fit"]["y"].mean(), data["fit"]["y"].std()
    scale = lambda y: (y - y_mean) / y_std
    u_net = LSTMNet(n_in, HIDDEN_U, 1)
    best = train(u_net, lambda q, y: pinball_loss(q, y, TAU0),
                 data["fit"]["X"], scale(data["fit"]["y"]), data["stop"]["X"], scale(data["stop"]["y"]))
    with torch.no_grad():
        u = {p: u_net(data[p]["X"]) * y_std + y_mean for p in PARTS}     # back to nT
    print(f"[{label}] threshold: best stop pinball {best:.4f} (standardised)")

    # Step 2: GPD on the exceedances z = y - u_hat > 0 (fit part for training, stop part for early stopping).
    exc = {p: data[p]["y"] > u[p] for p in ["fit", "stop"]}
    z = {p: (data[p]["y"] - u[p])[exc[p]] for p in ["fit", "stop"]}
    z_scale = z["fit"].std()
    gpd_net = LSTMNet(n_in, HIDDEN_GPD, 2)
    nll = lambda out, zz: gpd_nll_torch(zz, *gpd_params(out, z_scale))
    best = train(gpd_net, nll, data["fit"]["X"][exc["fit"]], z["fit"],
                 data["stop"]["X"][exc["stop"]], z["stop"], batch=64, weight_decay=WD_GPD)
    print(f"[{label}] GPD: {len(z['fit'])} fit / {len(z['stop'])} stop exceedances, best stop NLL {best:.4f}")

    # Quantiles: Q(0.8) = u_hat, higher levels from the GPD extrapolation formula.
    preds = {}
    for p in PARTS:
        with torch.no_grad():
            sigma, xi = (t.numpy() for t in gpd_params(gpd_net(data[p]["X"]), z_scale))
        up = u[p].numpy()
        q = np.column_stack([up if t == TAU0 else tail_quantile(t, up, sigma, xi, TAU0) for t in TAUS])
        preds[p] = {"u": up, "sigma": sigma, "xi": xi, "q": q}
    return preds


# ---------------------------------------------------------------- metrics (same formulas as evaluate_experiments.py)
def metrics(y, q, const_q):
    """Pinball / exceedance per tau, overall (0.8-0.95) and extremes (0.99-0.999) with skill vs constant."""
    pin = lambda qq, t: float(np.mean(np.maximum(t * (y - qq), (t - 1) * (y - qq))))
    row = {f"pin {t}": pin(q[:, i], t) for i, t in enumerate(TAUS)}
    row |= {f"exc {t}": float(np.mean(y > q[:, i])) for i, t in enumerate(TAUS)}
    mid, ext = TAUS[:3], TAUS[3:]
    row["overall"] = np.mean([row[f"pin {t}"] for t in mid])
    row["extremes"] = np.mean([row[f"pin {t}"] for t in ext])
    row["overall skill"] = 1 - row["overall"] / np.mean([pin(const_q[t], t) for t in mid])
    row["extremes skill"] = 1 - row["extremes"] / np.mean([pin(const_q[t], t) for t in ext])
    storm = y >= 100
    row["storms > q0.99"] = f"{int(np.sum(y[storm] > q[storm, TAUS.index(0.99)]))}/{int(storm.sum())}"
    return row


# ---------------------------------------------------------------- pass 1: plain EQRN-LSTM on the 7 covariates
daily = load_daily()
data1 = load_windows()
pred1 = fit_eqrn(data1, "pass 1")

# ---------------------------------------------------------------- feedback features
# A prediction made on window end date d targets day d+1. On day d+1 it becomes "yesterday's forecast for today",
# so we shift its date by one calendar day. Days without a pass-1 forecast on the previous day stay NaN
# (load_windows then drops the windows that contain them).
fc = pd.concat([pd.DataFrame({"fb_u": pred1[p]["u"], "fb_q99": pred1[p]["q"][:, TAUS.index(0.99)]},
                             index=data1[p]["dates"]) for p in PARTS])
fc.index = fc.index + pd.Timedelta(days=1)
feats = daily[COVARIATES].join(fc)                                   # aligned by date, NaN where missing
feats["fb_surp"] = feats["storm_today"] - feats["fb_u"]              # today's observed peak minus yesterday's u
# Sanity check of the alignment: storm_today on day t is Y_{t-1}, the target yesterday's forecast aimed at.
chk = daily[TARGET].shift(1, freq="D").reindex(feats.index)
assert np.allclose(feats["storm_today"][chk.notna()], chk.dropna())

# ---------------------------------------------------------------- pass 2: retrain both networks with feedback inputs
data2 = load_windows(features=feats)
for p in PARTS:
    print(f"{p}: {len(data1[p]['y'])} windows in pass 1, {len(data2[p]['y'])} in pass 2")
pred2 = fit_eqrn(data2, "pass 2")

# ---------------------------------------------------------------- compare pass 1 and pass 2 on the same val days
const_q = {t: daily.loc[daily.index < VAL_START, TARGET].quantile(t) for t in TAUS}
same = data1["val"]["dates"].isin(data2["val"]["dates"])
y_val = data2["val"]["y"].numpy()
table = pd.DataFrame({"pass 1 (no feedback)": metrics(y_val, pred1["val"]["q"][same], const_q),
                      "pass 2 (feedback)": metrics(y_val, pred2["val"]["q"], const_q)}).T
pd.set_option("display.width", 250)
print(f"\nValidation 2009-2019, {len(y_val)} days (pass-2 days; the summary script may use fewer)")
print(table[["overall", "overall skill", "extremes", "extremes skill", "storms > q0.99"]].to_string())
print(table[[f"pin {t}" for t in TAUS]].astype(float).round(3).to_string())
print(table[[f"exc {t}" for t in TAUS]].astype(float).round(4).to_string())
for lab, pr in [("pass 1", pred1["val"]), ("pass 2", pred2["val"])]:
    print(f"{lab}: xi on val in [{pr['xi'].min():.3f}, {pr['xi'].max():.3f}], median {np.median(pr['xi']):.3f}; "
          f"sigma median {np.median(pr['sigma']):.1f} nT")

# ---------------------------------------------------------------- save pass 2
config = {"model": "EQRN LSTM threshold + LSTM GPD, with own previous-day forecast as extra inputs (pass 2)",
          "tau0": TAU0, "seq_len": data2["fit"]["X"].shape[1], "inputs": list(feats.columns),
          "hidden_threshold": HIDDEN_U, "hidden_gpd": HIDDEN_GPD, "weight_decay_gpd": WD_GPD,
          "lr": 1e-3, "batch_threshold": 256, "batch_gpd": 64, "patience": 20, "seed": 1,
          "xi_val_range": [float(pred2["val"]["xi"].min()), float(pred2["val"]["xi"].max())],
          "pass1_val": table.loc["pass 1 (no feedback)"].to_dict(), "pass2_val": table.loc["pass 2 (feedback)"].to_dict()}
out = save_predictions(NAME, data2["val"]["dates"], y_val, pred2["val"]["q"], config)
print(f"saved to {out}")
