"""Make the figures and numbers for primer.tex from the OMNI2 hourly files.

Run from the repository root:  uv run python docs/primer/make_figures.py
Writes PDF figures to docs/primer/figures/ and prints the numbers quoted in the text.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "omni"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

BLUE, ORANGE, GREY, LIGHT = "#2a78d6", "#eb6834", "#52514e", "#b9b8b2"
WIDTH = 6.4  # inches, about \textwidth
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.6, "font.size": 8.5, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.bbox": "tight", "font.family": "serif",
})

# Same loading as explore_omni.ipynb: 0-based column -> name, and the fill codes (runs of 9s).
COLUMNS = {0: "year", 1: "doy", 2: "hour", 8: "b_mag", 16: "bz", 23: "density", 24: "v", 39: "sunspot", 40: "dst",
           50: "f107"}
FILL = {"b_mag": 999.9, "bz": 999.9, "density": 999.9, "v": 9999.0, "sunspot": 999, "dst": 99999, "f107": 999.9}
COVARIATES = ["storm_today", "dst_end", "min_bz", "hours_south", "max_b", "max_v", "max_vbs"]  # x1 ... x7


def load_omni(first_year=1995):
    frames = [pd.read_csv(f, sep=r"\s+", header=None, usecols=list(COLUMNS))
              for f in sorted(DATA_DIR.glob("omni2_*.dat")) if int(f.stem.split("_")[1]) >= first_year]
    df = pd.concat(frames, ignore_index=True).rename(columns=COLUMNS)
    for col, fill in FILL.items():
        df[col] = df[col].where(df[col] < fill)
    df["time"] = (pd.to_datetime(df.year.astype(str) + df.doy.astype(str).str.zfill(3), format="%Y%j")
                  + pd.to_timedelta(df.hour, unit="h"))
    df["v_bs"] = df.v * df.bz.clip(upper=0).abs() * 1e-3  # km/s * nT -> mV/m
    return df.drop(columns=["year", "doy", "hour"]).set_index("time")


def make_daily(hourly):
    by_day = hourly.resample("D")
    daily = pd.DataFrame({
        "storm_today": -by_day.dst.min(),                         # x1: today's peak storm strength
        "dst_end": by_day.dst.last(),                             # x2: Dst at 23 UT (all 24 hours present)
        "min_bz": by_day.bz.min(),                                # x3
        "hours_south": (hourly.bz < -5).resample("D").sum(),      # x4: hours with Bz < -5 nT
        "max_b": by_day.b_mag.max(),                              # x5: strongest IMF of the day
        "max_v": by_day.v.max(),                                  # x6
        "max_vbs": by_day.v_bs.max(),                             # x7: peak same-hour V*Bs
        "n_dst": by_day.dst.count(), "n_sw": by_day.bz.count(),
    })
    daily["y_next"] = daily.storm_today.shift(-1)
    usable = (daily.n_dst == 24) & (daily.n_dst.shift(-1) == 24) & (daily.n_sw >= 12) & daily.y_next.notna()
    return daily[usable].drop(columns=["n_dst", "n_sw"])


hourly = load_omni()
hourly = hourly.loc[: hourly.dst.last_valid_index()]
daily = make_daily(hourly)
y = daily.y_next

# ---------------------------------------------------------------- numbers for the text
print(f"hours: {len(hourly):,}  ({hourly.index.min()} to {hourly.index.max()})")
for thr in [-50, -100, -250]:
    print(f"share of hours with Dst < {thr}: {(hourly.dst < thr).mean() * 100:.2f}%")
print(f"usable days: {len(daily):,}")
for thr in [50, 100, 200, 250]:
    print(f"days with Y > {thr}: {(y > thr).sum()}  ({(y > thr).mean() * 100:.2f}%)")
print("Y quantiles:", y.quantile([0.5, 0.9, 0.95, 0.99, 0.999]).round(1).to_dict(), "max", y.max())
print("Y mean / std:", round(y.mean(), 1), round(y.std(), 1))
print("Spearman with Y:", daily[COVARIATES].corrwith(y, method="spearman").round(2).to_dict())
print("Spearman x1 vs x2:", round(daily.storm_today.corr(daily.dst_end, method="spearman"), 2))
# On storm days, does the fastest wind fall in the same hour as the most southward Bz?
hours = hourly.dropna(subset=["v", "bz"])
same = hours.groupby(hours.index.date).apply(lambda d: d.v.idxmax() == d.bz.idxmin())
stormy = pd.Index(daily.index[daily.max_vbs > 5].date)
print(f"days with max V*Bs > 5 mV/m: fastest wind and most southward Bz in the same hour on "
      f"{same.loc[same.index.isin(stormy)].mean() * 100:.0f}% of them")

u = y.quantile(0.95)
exc = y[y > u] - u
xi, _, sigma = stats.genpareto.fit(exc, floc=0)
p_u = (y > u).mean()
print(f"GPD above q0.95 = {u:.0f}: n = {len(exc)}, xi = {xi:.3f}, sigma = {sigma:.1f}")
for years in [10, 50, 100]:
    p = 1 / (365.25 * years)
    level = u + sigma / xi * ((p / p_u) ** (-xi) - 1)
    print(f"unconditional {years}-year daily return level: {level:.0f} nT")
for level in [422, 589, 850]:
    p = p_u * (1 + xi * (level - u) / sigma) ** (-1 / xi)
    print(f"GPD: expected days between Y > {level}: once every {1 / p / 365.25:.0f} years")

# ---------------------------------------------------------------- Figure 1: the whole record
fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.1), sharex=True, height_ratios=[2.2, 1])
axes[0].plot(hourly.index, hourly.dst, color=BLUE, linewidth=0.3)
for level, name in [(-50, "moderate"), (-100, "intense"), (-250, "super")]:
    axes[0].axhline(level, color=GREY, linestyle="--", linewidth=0.7)
    axes[0].text(1.01, level, name, va="center", fontsize=7, color=GREY,
                 transform=axes[0].get_yaxis_transform())
axes[0].set(ylabel="Dst (nT)", title="(a) Hourly Dst, 1995-2026: each downward spike is a storm")
axes[1].plot(hourly.index, hourly.sunspot, color=GREY, linewidth=0.5)
axes[1].set(ylabel="sunspot no.", title="(b) Sunspot number: the 11-year solar cycle")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_record.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2: May 2024 storm and the target
week = hourly.loc["2024-05-09":"2024-05-13 23:00"]
fig, axes = plt.subplots(4, 1, figsize=(WIDTH, 4.6), sharex=True)
panels = [("bz", "Bz GSM (nT)", "(a) IMF Bz: negative = southward"),
          ("v", "V (km/s)", "(b) Solar-wind speed"),
          ("v_bs", "V·Bs (mV/m)", "(c) Coupling V·Bs: energy input"),
          ("dst", "Dst (nT)", "(d) Dst; dots = each UT day's peak, -min(Dst)")]
for ax, (col, label, title) in zip(axes, panels):
    ax.plot(week.index, week[col], color=BLUE, linewidth=1.2)
    ax.set(ylabel=label, title=title)
    for day in pd.date_range("2024-05-10", "2024-05-13"):
        ax.axvline(day, color=GREY, linewidth=0.6, linestyle=":")
axes[0].axhline(0, color=GREY, linewidth=0.8)
mins = week.dst.groupby(week.index.date).idxmin()
axes[3].plot(mins.values, week.dst.loc[mins.values], "o", color=ORANGE, markersize=4)
for t, dx in zip(mins.values, [6, -52, 8, 6, 6]):
    axes[3].annotate(f"{-week.dst.loc[t]:.0f} nT", (t, week.dst.loc[t]), textcoords="offset points",
                     xytext=(dx, -3), fontsize=7, color=ORANGE)
axes[3].set_ylim(-470, 60)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_may2024.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3: tail and predictors
ys = np.sort(y.to_numpy())
surv = 1 - np.arange(1, len(ys) + 1) / (len(ys) + 1)
pos = ys > 0
grid = np.linspace(u, 900, 300)
gpd_surv = p_u * (1 + xi * (grid - u) / sigma) ** (-1 / xi)
q90 = y.quantile(0.9)
extreme = y > q90

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
axes[0].plot(ys[pos], surv[pos], ".", markersize=2.5, color=BLUE, label="data (daily)")
axes[0].plot(grid, gpd_surv, color=ORANGE, linewidth=1.3, label=rf"GPD fit above q0.95, $\xi$ = {xi:.2f}")
axes[0].axvline(589, color=GREY, linestyle=":", linewidth=0.9)
axes[0].text(600, 3e-2, "Mar 1989\n(−589 nT)", fontsize=6.5, color=GREY)
axes[0].set(xscale="log", yscale="log", xlabel="tomorrow's storm strength Y (nT)", ylabel="P(Y > y)",
            title="(a) Tail of Y: straight = power law")
axes[0].legend(loc="lower left", fontsize=7)
axes[1].plot(daily.loc[~extreme, "max_vbs"], y[~extreme], ".", markersize=2.5, color=LIGHT, label="other days")
axes[1].plot(daily.loc[extreme, "max_vbs"], y[extreme], ".", markersize=3, color=ORANGE,
             label=f"Y > q0.90 = {q90:.0f} nT")
axes[1].set(xscale="symlog", xlabel="today's max V·Bs (mV/m)", ylabel="Y (nT)",
            title="(b) Today's coupling vs tomorrow's storm")
axes[1].legend(loc="upper left", fontsize=7, frameon=True, framealpha=0.9, edgecolor="none")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_tail.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 4: storm days per year and the split
per_year = (y > 100).groupby(daily.index.year).sum()
n = len(daily)
cuts = [daily.index[int(0.70 * n)], daily.index[int(0.85 * n)]]
fig, ax = plt.subplots(figsize=(WIDTH, 1.9))
ax.bar(per_year.index, per_year.values, color=BLUE, width=0.8)
for c, name in zip(cuts, ["train | val", "val | test"]):
    x = c.year + c.day_of_year / 365 - 0.5
    ax.axvline(x, color=GREY, linestyle="--", linewidth=0.9)
    ax.text(x + 0.2, per_year.max() * 0.92, name, fontsize=7, color=GREY)
ax.set(ylabel="days with Y > 100 nT", title="Intense-storm days per year, with a 70/15/15 time split")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_split.pdf")
plt.close(fig)
print("cuts:", [str(c.date()) for c in cuts])
print("wrote figures to", FIG_DIR)
