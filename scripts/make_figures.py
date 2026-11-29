"""Make every figure, table and number in the report from the files in results/.

Run from the repository root:  uv run python scripts/make_figures.py
This script never trains anything; run the numbered scripts first.
Writes report/figures/*.pdf, report/tables/*.tex and report/numbers.tex.
"""

import matplotlib
matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt
import pandas as pd

from geomag import REPORT_DIR, RESULTS_DIR
from geomag.data import TARGET, load_omni, split_by_time
from geomag.numbers import write_numbers
from geomag.plotting import BLUE, GREY, TEXTWIDTH, save, use_style

FIG_DIR = REPORT_DIR / "figures"
use_style()

daily_file = RESULTS_DIR / "data" / "daily.parquet"
if not daily_file.exists():
    raise SystemExit(f"{daily_file} is missing: run  uv run python scripts/01_build_dataset.py  first")
daily = pd.read_parquet(daily_file)
y = daily[TARGET]
train, val, test = split_by_time(daily)
numbers = {}

# ---------------------------------------------------------------- Dst record with the train/val/test split
hourly = load_omni()
fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.2))
ax.plot(hourly.index, hourly.dst, color=BLUE, linewidth=0.3)
for start in [val.index.min(), test.index.min()]:
    ax.axvline(start, color=GREY, linestyle="--", linewidth=0.8)
for part, name in [(train, "train"), (val, "validation"), (test, "test")]:
    mid = part.index.min() + (part.index.max() - part.index.min()) / 2
    ax.text(mid, 40, name, ha="center", fontsize=7.5, color=GREY)
ax.set(ylabel="Dst (nT)", ylim=(-460, 70), xlim=(hourly.index.min(), hourly.index.max()))
fig.tight_layout()
save(fig, FIG_DIR / "fig_dst.pdf")

# ---------------------------------------------------------------- numbers quoted in the text
numbers.update({
    "NumDays": f"{len(daily):,}",
    "NumTrainDays": f"{len(train):,}",
    "NumValDays": f"{len(val):,}",
    "NumTestDays": f"{len(test):,}",
    "FirstYear": f"{daily.index.min():%Y}",
    "LastYear": f"{daily.index.max():%Y}",
    "MaxY": f"{y.max():.0f}",
})
write_numbers(numbers, REPORT_DIR / "numbers.tex")
