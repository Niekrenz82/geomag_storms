"""Shared setup for the model comparison: same data, windows, split, training loop and output format.

Every experiment script uses this, so the models differ only in the model itself.

Split (by date of day t, the last day in the input window; the target is Y_t = peak -Dst on day t+1):
    fit   1995-2005   train the networks / forests
    stop  2006-2008   early stopping and any tuning (the last 3 training years)
    val   2009-2019   reported performance (never used for fitting or choices)
    test  2020-      not touched
"""

import json

import numpy as np
import pandas as pd
import torch

from geomag import RESULTS_DIR
from geomag.data import COVARIATES, TARGET

TAU0 = 0.8                                     # threshold level of the EQRN models
TAUS = [0.8, 0.9, 0.95, 0.99, 0.995, 0.999]    # quantile levels every model must predict
SEQ_LEN = 7                                    # days of history in each input window
STOP_START, VAL_START, TEST_START = "2006-01-01", "2009-01-01", "2020-01-01"
EXP_DIR = RESULTS_DIR / "experiments"


def set_seed(seed=1):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_daily():
    return pd.read_parquet(RESULTS_DIR / "data" / "daily.parquet")


def load_windows(features=None, seq_len=SEQ_LEN):
    """Standardised input windows and targets for the parts 'fit', 'stop' and 'val'.

    features: daily DataFrame of input columns (default: the covariates x1..x7). Pass your own to add columns.
    Returns {part: {"X": tensor (n, seq_len, p), "y": tensor (n,) in nT, "dates": DatetimeIndex}}.
    Windows are built on the full table and assigned to a part by their last day, so the first val windows
    use history from the end of 2008 (past information, no leak). Windows with a gap or a NaN are dropped.
    Inputs are standardised with the mean / std of the fit part only.
    """
    daily = load_daily()
    feats = daily[COVARIATES] if features is None else features.reindex(daily.index)
    fit_rows = feats.index < STOP_START
    feats = (feats - feats[fit_rows].mean()) / feats[fit_rows].std()

    x, y, dates = feats.to_numpy(np.float32), daily[TARGET].to_numpy(np.float32), daily.index
    keep = [end for end in range(seq_len - 1, len(daily))
            if (dates[end] - dates[end - seq_len + 1]).days == seq_len - 1
            and not np.isnan(x[end - seq_len + 1:end + 1]).any()]
    X = np.stack([x[end - seq_len + 1:end + 1] for end in keep])
    Y, D = y[keep], dates[keep]

    parts = {"fit": D < STOP_START, "stop": (D >= STOP_START) & (D < VAL_START),
             "val": (D >= VAL_START) & (D < TEST_START)}
    return {name: {"X": torch.tensor(X[m]), "y": torch.tensor(Y[m]), "dates": D[m]} for name, m in parts.items()}


def pinball_loss(q, y, tau):
    """Quantile loss (mean). q, y: tensors of the same shape; tau: float or tensor broadcasting with q."""
    diff = y - q
    return torch.maximum(tau * diff, (tau - 1) * diff).mean()


def train(model, loss_fn, X, y, X_stop, y_stop, lr=1e-3, batch=256, max_epochs=300, patience=20,
          weight_decay=0.0):
    """Adam with mini-batches; early stopping on loss_fn(model(X_stop), y_stop). Restores the best weights.

    loss_fn(output, y) -> scalar tensor. Returns the best early-stopping loss.
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, wait = np.inf, None, 0
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            stop_loss = loss_fn(model(X_stop), y_stop).item()
        if stop_loss < best:
            best, best_state, wait = stop_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return best


def save_predictions(name, dates, y, quantiles, config):
    """Write results/experiments/<name>/val_predictions.parquet (columns y, q0.8, q0.9, ...) and config.json.

    quantiles: array (n, len(TAUS)) of predicted Q(tau) in nT for the val windows, in the order of TAUS.
    """
    out = EXP_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    q = np.asarray(quantiles, dtype=float)
    assert q.shape == (len(dates), len(TAUS)), q.shape
    df = pd.DataFrame(q, index=pd.DatetimeIndex(dates, name="time"), columns=[f"q{t}" for t in TAUS])
    df.insert(0, "y", np.asarray(y, dtype=float))
    df.to_parquet(out / "val_predictions.parquet")
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    return out
