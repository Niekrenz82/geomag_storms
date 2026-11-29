"""Load the OMNI2 hourly files and build the daily table (covariates x1..x7 and target Y).

The cleaning is the same as in docs/primer/make_figures.py and explore_omni.ipynb, so the numbers match.
"""

import pandas as pd

from geomag import DATA_DIR

# 0-based column in the OMNI2 files -> name, and the fill codes for "missing" (runs of 9s). See data/omni/omni2.text.
COLUMNS = {0: "year", 1: "doy", 2: "hour", 8: "b_mag", 16: "bz", 23: "density", 24: "v", 39: "sunspot", 40: "dst",
           50: "f107"}
FILL = {"b_mag": 999.9, "bz": 999.9, "density": 999.9, "v": 9999.0, "sunspot": 999, "dst": 99999, "f107": 999.9}

COVARIATES = ["storm_today", "dst_end", "min_bz", "hours_south", "max_b", "max_v", "max_vbs"]  # x1 ... x7
TARGET = "y_next"


def load_omni(first_year=1995, data_dir=DATA_DIR):
    """Hourly OMNI2 table indexed by time, fill codes set to NaN, trimmed after the last valid Dst hour."""
    files = [f for f in sorted(data_dir.glob("omni2_*.dat")) if int(f.stem.split("_")[1]) >= first_year]
    if not files:
        raise FileNotFoundError(f"no omni2_*.dat files in {data_dir}; see README for the download command")
    df = pd.concat([pd.read_csv(f, sep=r"\s+", header=None, usecols=list(COLUMNS)) for f in files],
                   ignore_index=True).rename(columns=COLUMNS)
    for col, fill in FILL.items():
        df[col] = df[col].where(df[col] < fill)
    df["time"] = (pd.to_datetime(df.year.astype(str) + df.doy.astype(str).str.zfill(3), format="%Y%j")
                  + pd.to_timedelta(df.hour, unit="h"))
    df["v_bs"] = df.v * df.bz.clip(upper=0).abs() * 1e-3  # km/s * nT -> mV/m
    df = df.drop(columns=["year", "doy", "hour"]).set_index("time")
    return df.loc[: df.dst.last_valid_index()]


def make_daily(hourly):
    """One row per usable day t: today's summaries x1..x7 and Y_t = tomorrow's peak -Dst.

    A day is usable if day t and day t+1 have all 24 Dst hours and day t has at least 12 solar-wind hours.
    """
    by_day = hourly.resample("D")
    daily = pd.DataFrame({
        "storm_today": -by_day.dst.min(),                         # x1: today's peak storm strength
        "dst_end": by_day.dst.last(),                             # x2: Dst at 23 UT
        "min_bz": by_day.bz.min(),                                # x3
        "hours_south": (hourly.bz < -5).resample("D").sum(),      # x4: hours with Bz < -5 nT
        "max_b": by_day.b_mag.max(),                              # x5: strongest IMF of the day
        "max_v": by_day.v.max(),                                  # x6
        "max_vbs": by_day.v_bs.max(),                             # x7: peak same-hour V*Bs
        "n_dst": by_day.dst.count(), "n_sw": by_day.bz.count(),
    })
    daily[TARGET] = daily.storm_today.shift(-1)
    usable = (daily.n_dst == 24) & (daily.n_dst.shift(-1) == 24) & (daily.n_sw >= 12) & daily[TARGET].notna()
    return daily[usable].drop(columns=["n_dst", "n_sw"])


def split_by_time(daily, val_start="2009-01-01", test_start="2020-01-01"):
    """Train / validation / test split by date (no shuffling, so no future information leaks into training).

    The cuts sit at the solar minima of Dec 2008 and Dec 2019, so each part holds one solar cycle:
    train = cycle 23 (plus the end of cycle 22), validation = cycle 24, test = cycle 25 (so far).
    """
    train = daily.loc[daily.index < val_start]
    val = daily.loc[(daily.index >= val_start) & (daily.index < test_start)]
    test = daily.loc[daily.index >= test_start]
    return train, val, test
