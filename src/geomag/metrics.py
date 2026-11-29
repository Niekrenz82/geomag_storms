"""Scores for the model comparison on the validation years.

  pinball(tau)   mean quantile loss at level tau in nT (lower is better)
  exceed(tau)    share of days with y > Q(tau); a calibrated model gives 1 - tau
  overall        mean pinball over tau = 0.8, 0.9, 0.95
  extremes       mean pinball over tau = 0.99, 0.995, 0.999
  skill          1 - loss / loss of the constant baseline (0 = no better than constant)
  storms missed  intense-storm days (y > 100 nT) with y above the predicted 99% quantile
Baseline "constant": the same quantiles every day, the empirical quantiles of y over the training years.
"""

import numpy as np
import pandas as pd

from geomag.data import TARGET
from geomag.experiment import EXP_DIR, TAUS, VAL_START, load_daily

MID, EXT = [0.8, 0.9, 0.95], [0.99, 0.995, 0.999]
STORM = 100.0


def pinball(y, q, tau):
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def load_predictions(exp_dir=EXP_DIR):
    """{name: DataFrame of q<tau> columns} with the constant baseline first, and y, on the days all models predict."""
    preds = {p.parent.name: pd.read_parquet(p) for p in sorted(exp_dir.glob("*/val_predictions.parquet"))}
    if not preds:
        return {}, None
    common = sorted(set.intersection(*(set(df.index) for df in preds.values())))
    preds = {k: v.loc[common] for k, v in preds.items()}
    daily = load_daily()
    y_train = daily.loc[daily.index < VAL_START, TARGET]
    const = pd.DataFrame({f"q{t}": y_train.quantile(t) for t in TAUS}, index=common)
    y = next(iter(preds.values()))["y"].to_numpy()
    return {"constant": const, **preds}, y


def score(models, y):
    """One row per model with every score listed in the module docstring."""
    storm = y > STORM
    rows = []
    for name, df in models.items():
        row = {"model": name}
        for t in TAUS:
            q = df[f"q{t}"].to_numpy()
            row[f"pinball {t}"] = pinball(y, q, t)
            row[f"exceed {t}"] = float(np.mean(y > q))
        row["overall"] = np.mean([row[f"pinball {t}"] for t in MID])
        row["extremes"] = np.mean([row[f"pinball {t}"] for t in EXT])
        row["storms missed"] = int(np.sum(y[storm] > df["q0.99"].to_numpy()[storm]))
        rows.append(row)
    res = pd.DataFrame(rows).set_index("model")
    for col in ["overall", "extremes"]:
        res[f"{col} skill"] = 1 - res[col] / res.loc["constant", col]
    return res
