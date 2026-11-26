"""Make the slide-sized figures for presentation.tex from the OMNI2 hourly files.

Run from the repository root:  uv run python docs/presentation/make_figures.py
Writes PDF figures to docs/presentation/figures/. Loading and cleaning are the same as in
docs/primer/make_figures.py and explore_omni.ipynb.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "omni"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

BLUE, ORANGE, GREY, LIGHT = "#2a78d6", "#eb6834", "#52514e", "#b9b8b2"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.6, "font.size": 9, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.bbox": "tight", "font.family": "sans-serif",
})

COLUMNS = {0: "year", 1: "doy", 2: "hour", 8: "b_mag", 16: "bz", 24: "v", 40: "dst"}
FILL = {"b_mag": 999.9, "bz": 999.9, "v": 9999.0, "dst": 99999}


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
        "storm_today": -by_day.dst.min(),   # x1: today's peak storm strength
        "max_v": by_day.v.max(),            # x6: today's maximum solar-wind speed
        "n_dst": by_day.dst.count(), "n_sw": by_day.bz.count(),
    })
    daily["y_next"] = daily.storm_today.shift(-1)
    usable = (daily.n_dst == 24) & (daily.n_dst.shift(-1) == 24) & (daily.n_sw >= 12) & daily.y_next.notna()
    return daily[usable].drop(columns=["n_dst", "n_sw"])


def top_storms(dst, k=8, gap_days=5):
    """The k deepest hourly Dst minima that are at least gap_days apart (one circle per storm)."""
    s = dst.dropna().sort_values()
    picked = []
    for t, v in s.items():
        if all(abs((t - p).total_seconds()) > gap_days * 86400 for p, _ in picked):
            picked.append((t, v))
        if len(picked) == k:
            break
    return picked


hourly = load_omni()
hourly = hourly.loc[: hourly.dst.last_valid_index()]
daily = make_daily(hourly)
y = daily.y_next

# ---------------------------------------------------------------- Dst record with the largest storms circled
storms = top_storms(hourly.dst)
fig, ax = plt.subplots(figsize=(6.0, 2.35))
ax.plot(hourly.index, hourly.dst, color=BLUE, linewidth=0.3)
for level, name in [(-100, "intense"), (-250, "super")]:
    ax.axhline(level, color=GREY, linestyle="--", linewidth=0.7)
    ax.text(1.005, level, name, va="center", fontsize=7.5, color=GREY, transform=ax.get_yaxis_transform())
ts = [t for t, _ in storms]
vs = [v for _, v in storms]
ax.scatter(ts, vs, s=70, facecolors="none", edgecolors=ORANGE, linewidths=1.4, zorder=3)
# Labels are placed by hand in empty parts of the plot (before 2000, 2006-2010, 2017-2022), with leader lines.
LABEL_POS = {"2000-04": ("1995-03-01", -268), "2000-07": ("1995-03-01", -328), "2001-03": ("1995-03-01", -388),
             "2004-11": ("2006-04-01", -300), "2003-10": ("2006-04-01", -360), "2003-11": ("2006-04-01", -420),
             "2024-10": ("2016-10-01", -330), "2024-05": ("2016-10-01", -400)}
for t, v in storms:
    lx, ly = LABEL_POS[f"{t:%Y-%m}"]
    ax.annotate(f"{t:%b %Y}  −{-v:.0f}", (t, v), xytext=(pd.Timestamp(lx), ly), ha="left", va="center",
                fontsize=7, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.6, alpha=0.7, shrinkB=5))
ax.set(ylabel="Dst (nT)", ylim=(-460, 70), xlim=(hourly.index.min(), hourly.index.max()))
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_dst_storms.pdf")
plt.close(fig)
print("top storms:", [(str(t), v) for t, v in storms])

# ---------------------------------------------------------------- two covariates vs tomorrow's storm strength
q99 = y.quantile(0.99)
ext = y > q99
rho1 = daily.storm_today.corr(y, method="spearman")
rho6 = daily.max_v.corr(y, method="spearman")
fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.3), sharey=True)
for ax, col, xlabel, title, rho in [
        (axes[0], "storm_today", r"today's storm strength $-\min\,\mathrm{Dst}$ (nT)",
         r"(a) $x_1$: storm today", rho1),
        (axes[1], "max_v", "today's max solar-wind speed (km/s)",
         r"(b) $x_6$: solar-wind speed", rho6)]:
    ax.scatter(daily.loc[~ext, col], y[~ext], s=3, color=LIGHT, lw=0, label="other days")
    ax.scatter(daily.loc[ext, col], y[ext], s=7, color=ORANGE, lw=0, label=f"Y > q0.99 = {q99:.0f} nT")
    ax.set(xlabel=xlabel)
    ax.set_title(rf"{title}  ($\rho_S$ = {rho:.2f})", fontsize=8)
axes[0].set_ylabel("tomorrow's strength Y (nT)")
axes[0].legend(loc="upper left", fontsize=7, markerscale=2.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_covariates.pdf")
plt.close(fig)
print(f"q0.99 = {q99:.0f}, Spearman x1 {rho1:.2f}, x6 {rho6:.2f}")

# ---------------------------------------------------------------- histogram of Y: no data beyond the largest day
# Two versions for a beamer overlay: the plain histogram, then the same plot with a smooth line that
# sketches a tail through the empty region (an illustration only, not a fitted model).
y_max = y.max()
q999 = y.quantile(0.999)


def histogram(with_tail):
    fig, ax = plt.subplots(figsize=(3.4, 2.65))
    ax.hist(y, bins=np.arange(-20, y_max + 20, 20), color=BLUE, edgecolor="white", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_xlim(-20, 900)
    ax.set_ylim(0.6, 6000)
    ax.axvspan(y_max + 10, 900, color=ORANGE, alpha=0.10, lw=0)
    ax.axvline(y_max, color=GREY, linestyle="--", linewidth=0.9)
    ax.text(y_max - 12, 1500, f"largest day\nin 32 years\n({y_max:.0f} nT)", fontsize=7, color=GREY, ha="right")
    ax.axvline(589, color=ORANGE, linestyle=":", linewidth=1.0)
    ax.text(597, 1500, "Mar 1989\n(589 nT)", fontsize=7, color=ORANGE)
    if with_tail:
        x = np.linspace(120, 900, 300)
        ax.plot(x, 35 * (x / 120) ** -1.96, color=ORANGE, linewidth=2.0)  # smooth sketch, ~0.7 at 900 nT
        ax.text(640, 4, "tail model", fontsize=8, color=ORANGE, fontweight="bold")
    else:
        ax.text(750, 12, "?", fontsize=40, color=ORANGE, ha="center", va="center", fontweight="bold")
    ax.set(xlabel="tomorrow's storm strength Y (nT)", ylabel="number of days (log)")
    ax.set_title(f"{len(y):,} days; only {(y > q999).sum()} above $q_{{0.999}}$ = {q999:.0f} nT", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / ("fig_histogram_tail.pdf" if with_tail else "fig_histogram.pdf"))
    plt.close(fig)


histogram(with_tail=False)
histogram(with_tail=True)
print(f"max Y {y_max:.0f}, q0.999 {q999:.0f}, days above {(y > q999).sum()}")
