"""Step 1: build the daily modelling table from the hourly OMNI2 files.

Run from the repository root:  uv run python scripts/01_build_dataset.py
Writes results/data/daily.parquet (x1..x7 and the target y_next, one row per usable day).
"""

from geomag import RESULTS_DIR
from geomag.data import COVARIATES, TARGET, load_omni, make_daily, split_by_time

out = RESULTS_DIR / "data" / "daily.parquet"
out.parent.mkdir(parents=True, exist_ok=True)

hourly = load_omni()
daily = make_daily(hourly)
daily[COVARIATES + [TARGET]].to_parquet(out)

train, val, test = split_by_time(daily)
print(f"hours: {len(hourly):,}  ({hourly.index.min()} to {hourly.index.max()})")
print(f"usable days: {len(daily):,}  (train {len(train):,}, val {len(val):,}, test {len(test):,})")
print(f"wrote {out}")
