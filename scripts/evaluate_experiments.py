"""Compare all experiments on the validation years (2009-2019) with the same metrics.

Run from the repository root:  uv run python scripts/evaluate_experiments.py
Reads results/experiments/*/val_predictions.parquet, writes results/experiments/summary.md.
The metrics are defined in src/geomag/metrics.py (the report tables use the same code).
"""

from geomag.experiment import EXP_DIR, TAUS
from geomag.metrics import STORM, load_predictions, score

models, y = load_predictions()
if not models:
    raise SystemExit(f"no predictions in {EXP_DIR}")
res = score(models, y)
n_storm = int((y > STORM).sum())

summary = res[["overall", "overall skill", "extremes", "extremes skill", "storms missed"]]
pin = res[[f"pinball {t}" for t in TAUS]].rename(columns=lambda c: c.split()[1])
exc = res[[f"exceed {t}" for t in TAUS]].rename(columns=lambda c: c.split()[1])
exc.loc["target (1 - tau)"] = [1 - t for t in TAUS]

text = (f"Validation 2009-2019, {len(y)} days, {n_storm} intense-storm days (y > {STORM:.0f} nT)\n\n"
        f"## Summary (pinball loss in nT, lower is better; storms missed out of {n_storm})\n\n"
        f"{summary.to_markdown(floatfmt='.3f')}\n\n"
        f"## Pinball loss per tau\n\n{pin.to_markdown(floatfmt='.3f')}\n\n"
        f"## Exceedance rate per tau (calibrated = 1 - tau)\n\n{exc.to_markdown(floatfmt='.4f')}\n")
(EXP_DIR / "summary.md").write_text(text)
print(text)
