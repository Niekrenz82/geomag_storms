"""Experiment `lstm_direct`: one LSTM predicts all quantile levels directly (no extreme value theory).

Comparison model for EQRN. EQRN predicts a threshold quantile Q(0.8) and models the excess above it with a
GPD tail, so it can extrapolate to high levels. This model skips the GPD: an LSTM reads the last 7 days of
covariates and outputs Q(tau) for every tau in TAUS, trained with the pinball loss at each tau.

Non-crossing: the network outputs 6 numbers (o_1, ..., o_6). Q(0.8) = o_1 and every next quantile adds a
positive step, Q(tau_k) = Q(tau_{k-1}) + softplus(o_k), so Q(0.8) <= Q(0.9) <= ... <= Q(0.999) always.

Data limitation: with ~4000 fit days, only ~4 lie above the true 0.999 quantile (and ~20 above 0.995), so the
pinball loss for the top levels is driven by a handful of days. Without a tail model the network cannot really
learn these quantiles; it can only interpolate what it has seen.

Run from the repository root:  uv run python scripts/exp_lstm_direct.py
"""

import time

import numpy as np
import torch
from torch import nn

from geomag.experiment import TAUS, load_windows, pinball_loss, save_predictions, set_seed, train

NAME = "lstm_direct"
HIDDEN_GRID = [8, 16, 32]   # light tuning: LSTM size chosen by the multi-quantile loss on 'stop'
LR, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 256, 300, 20
TAU_T = torch.tensor(TAUS)   # quantile levels as a tensor, shape (6,)


# ---------------------------------------------------------------- 1. data
data = load_windows()                       # inputs already standardised with fit-part statistics
fit, stop, val = data["fit"], data["stop"], data["val"]
y_mean, y_std = fit["y"].mean(), fit["y"].std()   # scale the target with fit-part statistics only


def scale(y):
    return (y - y_mean) / y_std


print(f"windows: fit {len(fit['y'])}, stop {len(stop['y'])}, val {len(val['y'])}")
for t in TAUS:   # how many fit days lie above the empirical tau-quantile: the data each level learns from
    print(f"  tau {t}: {int((fit['y'] > fit['y'].quantile(t)).sum())} fit days above the quantile")


# ---------------------------------------------------------------- 2. model
class LSTMQuantiles(nn.Module):
    """LSTM over the 7-day window -> last hidden state -> Linear -> 6 non-crossing quantiles (scaled units)."""

    def __init__(self, n_in, hidden, n_tau=len(TAUS)):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_in, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_tau)

    def forward(self, x):                          # x: (batch, 7, n_in)
        _, (h, _) = self.lstm(x)                   # h[-1]: hidden state after the last day, (batch, hidden)
        o = self.head(h[-1])                       # (batch, 6)
        steps = nn.functional.softplus(o[:, 1:])   # positive gaps between neighbouring quantiles
        return torch.cat([o[:, :1], o[:, :1] + torch.cumsum(steps, dim=1)], dim=1)


def multi_pinball(q, y):
    """Mean over all taus of the pinball loss. q: (n, 6), y: (n,) -> broadcast y against every column."""
    return pinball_loss(q, y[:, None], TAU_T)


# ---------------------------------------------------------------- 3. train, light tuning of the size on 'stop'
y_fit, y_stop = scale(fit["y"]), scale(stop["y"])
best = None
for hidden in HIDDEN_GRID:
    set_seed(1)
    t0 = time.time()
    model = LSTMQuantiles(fit["X"].shape[2], hidden)
    stop_loss = train(model, multi_pinball, fit["X"], y_fit, stop["X"], y_stop,
                      lr=LR, batch=BATCH, max_epochs=MAX_EPOCHS, patience=PATIENCE)
    print(f"hidden {hidden:2d}: best stop loss {stop_loss:.4f} (scaled units), {time.time() - t0:.0f}s")
    if best is None or stop_loss < best[0]:
        best = (stop_loss, hidden, model)
stop_loss, hidden, model = best
print(f"chosen hidden = {hidden}")


# ---------------------------------------------------------------- 4. predict val, back to nT, save
with torch.no_grad():
    q_val = (model(val["X"]) * y_std + y_mean).numpy()   # (n_val, 6) in nT, columns in TAUS order

y_val = val["y"].numpy()
for k, t in enumerate(TAUS):
    print(f"  val tau {t}: share y > Q = {np.mean(y_val > q_val[:, k]):.4f} (target {1 - t:.3f}), "
          f"median Q = {np.median(q_val[:, k]):.1f} nT")

config = {"model": "LSTM -> Linear(len(TAUS)), non-crossing via cumulative softplus, no GPD",
          "seq_len": fit["X"].shape[1], "hidden": hidden, "hidden_grid": HIDDEN_GRID, "lr": LR, "batch": BATCH,
          "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "loss": "mean pinball over TAUS (target scaled)",
          "y_scaling": {"mean": float(y_mean), "std": float(y_std)}, "best_stop_loss": stop_loss, "seed": 1}
print("saved to", save_predictions(NAME, val["dates"], y_val, q_val, config))
