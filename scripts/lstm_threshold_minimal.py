"""Minimal LSTM for the threshold quantile u(x) = Q_x(tau0) (step 1 of EQRN, LSTM version).

Idea: instead of feeding the network only today's covariates x_t, feed the last SEQ_LEN days
(x_{t-SEQ_LEN+1}, ..., x_t) and let an LSTM summarise them. The output is one number, the predicted
tau0-quantile of Y_t = tomorrow's peak -Dst. It is trained with the pinball (quantile) loss.

Run from the repository root:  uv run python scripts/lstm_threshold_minimal.py
Needs results/data/daily.parquet (from scripts/01_build_dataset.py). Writes nothing, only prints.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from geomag import RESULTS_DIR
from geomag.data import COVARIATES, TARGET, split_by_time

TAU0 = 0.8       # quantile level of the threshold
SEQ_LEN = 7      # days of history the LSTM sees
HIDDEN = 16      # size of the LSTM hidden state
LR = 1e-3
BATCH = 256
MAX_EPOCHS = 200
PATIENCE = 20    # early stopping: stop after this many epochs without validation improvement
torch.manual_seed(1)
np.random.seed(1)


# ---------------------------------------------------------------- 1. data -> sequences
def make_windows(df, seq_len):
    """Turn a daily table into (X, y): X[i] = the seq_len days ending on day t, y[i] = Y_t.

    A window is kept only if its days are consecutive (the daily table has a few gaps where data was missing)
    and it has no missing covariate (2 days in 2003 lack solar-wind speed).
    X has shape (n_windows, seq_len, n_covariates), y has shape (n_windows,).
    """
    x, y, dates = df[COVARIATES].to_numpy(np.float32), df[TARGET].to_numpy(np.float32), df.index
    X, Y = [], []
    for end in range(seq_len - 1, len(df)):
        start = end - seq_len + 1
        consecutive = (dates[end] - dates[start]).days == seq_len - 1
        if consecutive and not np.isnan(x[start:end + 1]).any():
            X.append(x[start:end + 1])
            Y.append(y[end])
    return torch.tensor(np.array(X)), torch.tensor(np.array(Y))


daily = pd.read_parquet(RESULTS_DIR / "data" / "daily.parquet")
train, val, test = split_by_time(daily)   # test is not used here

# Standardise inputs and target with TRAIN statistics only (so nothing leaks from validation).
x_mean, x_std = train[COVARIATES].mean(), train[COVARIATES].std()
y_mean, y_std = train[TARGET].mean(), train[TARGET].std()


def standardise(df):
    out = df.copy()
    out[COVARIATES] = (df[COVARIATES] - x_mean) / x_std
    out[TARGET] = (df[TARGET] - y_mean) / y_std
    return out


X_train, y_train = make_windows(standardise(train), SEQ_LEN)
X_val, y_val = make_windows(standardise(val), SEQ_LEN)
print(f"train windows {tuple(X_train.shape)}, val windows {tuple(X_val.shape)}")


# ---------------------------------------------------------------- 2. model
class LSTMQuantile(nn.Module):
    """LSTM reads the sequence day by day; its last hidden state goes through a linear layer -> u."""

    def __init__(self, n_in, hidden):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_in, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                 # x: (batch, seq_len, n_in)
        out, (h, c) = self.lstm(x)        # h: (1, batch, hidden) = hidden state after the last day
        return self.head(h[-1]).squeeze(-1)   # (batch,)


def pinball_loss(y, q, tau=TAU0):
    """Quantile loss: under-prediction (y > q) costs tau, over-prediction costs (1 - tau).

    Its minimiser is the tau-quantile, so with tau = 0.8 about 80% of y should end up below q.
    """
    diff = y - q
    return torch.maximum(tau * diff, (tau - 1) * diff).mean()


model = LSTMQuantile(len(COVARIATES), HIDDEN)
opt = torch.optim.Adam(model.parameters(), lr=LR)


# ---------------------------------------------------------------- 3. training with early stopping
best_val, best_state, wait = np.inf, None, 0
for epoch in range(MAX_EPOCHS):
    model.train()
    perm = torch.randperm(len(X_train))   # shuffling windows is fine: each window carries its own history
    for i in range(0, len(perm), BATCH):
        idx = perm[i:i + BATCH]
        loss = pinball_loss(y_train[idx], model(X_train[idx]))
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        val_loss = pinball_loss(y_val, model(X_val)).item()
    if val_loss < best_val:
        best_val, best_state, wait = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
    else:
        wait += 1
        if wait >= PATIENCE:
            break
    if epoch % 10 == 0:
        print(f"epoch {epoch:3d}  train (last batch) {loss.item():.4f}  val {val_loss:.4f}")

model.load_state_dict(best_state)
print(f"stopped after epoch {epoch}, best val pinball loss {best_val:.4f} (standardised units)")


# ---------------------------------------------------------------- 4. check on validation (original nT units)
with torch.no_grad():
    u_val = model(X_val) * y_std + y_mean     # predicted threshold, back in nT
y_val_nT = y_val * y_std + y_mean

# Baseline: one constant threshold for every day, the empirical tau0-quantile of the training targets.
u_const = torch.full_like(y_val_nT, float(train[TARGET].quantile(TAU0)))

print(f"\n{'':22s}{'pinball (nT)':>14s}{'share y <= u':>14s}   (target share = {TAU0})")
for name, u in [("constant quantile", u_const), ("LSTM", u_val)]:
    print(f"{name:22s}{pinball_loss(y_val_nT, u).item():14.3f}{(y_val_nT <= u).float().mean().item():14.3f}")
print(f"\nLSTM threshold on val days: min {u_val.min():.1f}, median {u_val.median():.1f}, max {u_val.max():.1f} nT")
