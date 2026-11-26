"""Figures and numbers for evt_explainer.tex.

Run from the repository root:  uv run python docs/evt/make_figures.py
Writes five figures to docs/evt/figures/ and prints every number quoted in the text.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, LIGHT = "#2a78d6", "#eb6834", "#52514e", "#b9b8b2"
SHADES = ["#a9c8ef", "#5f9be0", "#1f4f94"]  # light -> dark: small n / low threshold -> large n / high threshold
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
    "grid.linewidth": 0.6, "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.bbox": "tight", "font.family": "serif",
})


def gpd_quantile_tail(tau, u, sigma, xi, tau0):
    """Q(tau) = u + sigma/xi * [((1-tau0)/(1-tau))^xi - 1]  (xi != 0)."""
    return u + sigma / xi * (((1 - tau0) / (1 - tau)) ** xi - 1)


# ===================================================================== Figure 1: maxima converge to a GEV
# Exact CDFs of the normalised maximum of n draws, F(a_n y + b_n)^n, against the limit.
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.35))
ns = [2, 5, 50]
y = np.linspace(-2.5, 5, 500)
for n, c in zip(ns, SHADES):
    axes[0].plot(y, np.clip(1 - np.exp(-y) / n, 0, None) ** n, color=c, label=f"$n={n}$")
axes[0].plot(y, np.exp(-np.exp(-y)), "--", color=ORANGE, label="limit")
axes[0].set(title=r"(a) Exponential $\to$ Gumbel", xlabel=r"$M_n-\log n$", ylabel=r"$P(\text{normalised }M_n\leq y)$")
y = np.linspace(0.05, 4, 500)
for n, c in zip(ns, SHADES):
    axes[1].plot(y, np.clip(1 - y ** -2.0 / n, 0, None) ** n, color=c)
axes[1].plot(y, np.exp(-y ** -2.0), "--", color=ORANGE)
axes[1].set(title=r"(b) Pareto, $\alpha=2$ $\to$ Fréchet", xlabel=r"$M_n/\sqrt{n}$")
y = np.linspace(-4, 0.5, 500)
for n, c in zip(ns, SHADES):
    axes[2].plot(y, np.clip(1 + y / n, 0, 1) ** n, color=c)
axes[2].plot(y, np.exp(np.minimum(y, 0)), "--", color=ORANGE)
axes[2].set(title=r"(c) Uniform $\to$ Weibull", xlabel=r"$n\,(M_n-1)$")
axes[0].legend(loc="upper left", fontsize=7)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_maxima.pdf")
plt.close(fig)

# ===================================================================== Figure 2: exceedances converge to a GPD
print("--- Figure 2: P(Y-u > sigma(u) s | Y>u), sigma(u) = sf(u)/pdf(u) ---")
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
cases = [(axes[0], stats.norm(), 0.0, 6, r"(a) Normal: limit $e^{-s}$ ($\xi=0$)"),
         (axes[1], stats.t(4), 0.25, 30, r"(b) Student-$t_4$: limit $(1+s/4)^{-4}$ ($\xi=0.25$)")]
for ax, dist, xi, smax, title in cases:
    s = np.linspace(0, smax, 400)
    limit = np.exp(-s) if xi == 0 else (1 + xi * s) ** (-1 / xi)
    s_check = 4 if xi == 0 else 20
    for tau0, c in zip([0.9, 0.99, 0.999], SHADES):
        u = dist.ppf(tau0)
        sig = dist.sf(u) / dist.pdf(u)
        surv = dist.sf(u + sig * s) / dist.sf(u)
        ax.plot(s, surv, color=c, label=rf"$\tau_0={tau0}$ ($u={u:.2f}$)")
        exact = dist.sf(u + sig * s_check) / dist.sf(u)
        lim = np.exp(-s_check) if xi == 0 else (1 + xi * s_check) ** (-1 / xi)
        print(f"{dist.dist.name} tau0={tau0}: u={u:.3f} sigma(u)={sig:.3f} sigma(u)/u={sig / u:.3f} "
              f"1/u={1 / u:.3f}  at s={s_check}: exact/limit = {exact / lim:.3f}")
    ax.plot(s, limit, "--", color=ORANGE, label="GPD limit")
    ax.set(yscale="log", ylim=(1e-4, 1.2), title=title, xlabel=r"standardised excess $s=(Y-u)/\sigma(u)$",
           ylabel="conditional survival")
    ax.legend(loc="lower left", fontsize=6.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_exceedances.pdf")
plt.close(fig)

# ===================================================================== OMNI data: daily storm strength
cols = {0: "year", 1: "doy", 2: "hour", 40: "dst"}
frames = [pd.read_csv(f, sep=r"\s+", header=None, usecols=list(cols)).rename(columns=cols)
          for f in sorted((ROOT / "data/omni").glob("omni2_*.dat"))]
hourly = pd.concat(frames, ignore_index=True)
hourly = hourly[hourly.dst < 9999]  # 99999 = missing
day = hourly.groupby(["year", "doy"]).dst.agg(["min", "count"]).reset_index()
day = day[day["count"] >= 20].reset_index(drop=True)  # need most of the day
strength = -day["min"].to_numpy(float)  # daily storm strength -min(Dst), nT
print(f"\n--- OMNI: {len(strength)} days {day.year.min()}-{day.year.max()}, max -min Dst = {strength.max():.0f} nT")


def fit_gpd(z):
    xi, _, sigma = stats.genpareto.fit(z, floc=0)
    return xi, sigma


# ===================================================================== Figure 3: unconditional GPD for Dst
TAU0 = 0.9
u0 = np.quantile(strength, TAU0)
z0 = strength[strength > u0] - u0
xi0, sig0 = fit_gpd(z0)
print(f"tau0={TAU0}: u={u0:.0f} nT, {len(z0)} exceedances, xi={xi0:.3f} (se {(1 + xi0) / np.sqrt(len(z0)):.3f}),"
      f" sigma={sig0:.1f}")
for tau in [0.8, 0.95, 0.975, 0.99]:
    u = np.quantile(strength, tau)
    z = strength[strength > u] - u
    xi, sg = fit_gpd(z)
    print(f"  tau0={tau}: u={u:.0f}, n={len(z)}, xi={xi:.3f} (se {(1 + xi) / np.sqrt(len(z)):.3f}), sigma={sg:.1f}")

tau_1000 = 1 - 1 / 1000
tau_100y = 1 - 1 / (365.25 * 100)
q1000 = gpd_quantile_tail(tau_1000, u0, sig0, xi0, TAU0)
q100y = gpd_quantile_tail(tau_100y, u0, sig0, xi0, TAU0)
q100y_exp = u0 + sig0 * np.log((1 - TAU0) / (1 - tau_100y))
q100y_exp_mean = u0 + z0.mean() * np.log((1 - TAU0) / (1 - tau_100y))
print(f"Q(0.999) = {q1000:.0f} nT (empirical {np.quantile(strength, tau_1000):.0f}); "
      f"100-year daily level = {q100y:.0f} nT; with xi=0 and sigma={sig0:.1f}: {q100y_exp:.0f}; "
      f"exponential fit (sigma=mean excess {z0.mean():.1f}): {q100y_exp_mean:.0f}")
se0 = (1 + xi0) / np.sqrt(len(z0))
lo, hi = xi0 - 1.96 * se0, xi0 + 1.96 * se0
print(f"xi 95% interval [{lo:.2f}, {hi:.2f}] -> 100-year level (sigma fixed) "
      f"{gpd_quantile_tail(tau_100y, u0, sig0, lo, TAU0):.0f} to {gpd_quantile_tail(tau_100y, u0, sig0, hi, TAU0):.0f} nT")
u95 = np.quantile(strength, 0.95)
xi95, sig95 = fit_gpd(strength[strength > u95] - u95)
print(f"100-year level from the tau0=0.95 fit: {gpd_quantile_tail(tau_100y, u95, sig95, xi95, 0.95):.0f} nT")

fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.4))
grid_u = np.arange(0, 201, 2)
me = np.array([(strength[strength > u] - u).mean() for u in grid_u])
me_se = np.array([(strength[strength > u] - u).std() / np.sqrt((strength > u).sum()) for u in grid_u])
axes[0].fill_between(grid_u, me - 1.96 * me_se, me + 1.96 * me_se, color=BLUE, alpha=0.15, lw=0)
axes[0].plot(grid_u, me, color=BLUE)
axes[0].axvline(u0, color=ORANGE, ls="--", lw=1)
axes[0].set(title="(a) Mean excess", xlabel="threshold $u$ (nT)", ylabel=r"mean of $Y-u$ given $Y>u$")
taus = np.linspace(0.7, 0.995, 40)
us, xis, ses = [], [], []
for tau in taus:
    u = np.quantile(strength, tau)
    z = strength[strength > u] - u
    xi, _ = fit_gpd(z)
    us.append(u), xis.append(xi), ses.append((1 + xi) / np.sqrt(len(z)))
us, xis, ses = map(np.array, (us, xis, ses))
axes[1].fill_between(us, xis - 1.96 * ses, xis + 1.96 * ses, color=BLUE, alpha=0.15, lw=0)
axes[1].plot(us, xis, color=BLUE)
axes[1].axvline(u0, color=ORANGE, ls="--", lw=1)
axes[1].axhline(0, color=GREY, lw=0.6)
axes[1].set(title=r"(b) Estimated $\xi$", xlabel="threshold $u$ (nT)", ylabel=r"$\hat\xi$", ylim=(-0.4, 0.8))
zs = np.sort(z0)
emp = 1 - (np.arange(1, len(zs) + 1) - 0.5) / len(zs)
grid_z = np.linspace(0, zs.max() * 1.05, 300)
axes[2].plot(zs, emp, ".", ms=2.5, color=GREY, label="data")
axes[2].plot(grid_z, stats.genpareto.sf(grid_z, xi0, scale=sig0), color=BLUE, label=rf"GPD, $\hat\xi={xi0:.2f}$")
axes[2].plot(grid_z, np.exp(-grid_z / z0.mean()), "--", color=ORANGE, label=r"exponential ($\xi=0$)")
axes[2].set(yscale="log", ylim=(3e-4, 1.2), title=rf"(c) Excesses above $u={u0:.0f}$ nT",
            xlabel="excess $z$ (nT)", ylabel=r"$P(Z>z)$")
axes[2].legend(loc="upper right", fontsize=6.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_dst_gpd.pdf")
plt.close(fig)

# ===================================================================== Figure 4: constant vs conditional threshold
print("\n--- Figure 4: simulated Y = s(x) * eps, eps ~ t_4, s(x) = exp(0.3 + x) ---")
rng = np.random.default_rng(3)
n = 2000
x = rng.uniform(-1, 1, n)
s_x = np.exp(0.3 + x)
y = s_x * rng.standard_t(4, n)
u_const = np.quantile(y, TAU0)
q_eps = stats.t(4).ppf(TAU0)
u_x = s_x * q_eps
sig_eps = stats.t(4).sf(q_eps) / stats.t(4).pdf(q_eps)
for name, exc in [("constant", y > u_const), ("conditional", y > u_x)]:
    print(f"{name}: exceedances with x<0: {exc[x < 0].sum()}, with x>0: {exc[x > 0].sum()}, "
          f"rate x<-0.5: {exc[x < -0.5].mean():.3f}, x>0.5: {exc[x > 0.5].mean():.3f}")
print(f"t4 quantile {q_eps:.3f}, sigma_eps(u) = sf/pdf = {sig_eps:.3f}")
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
gx = np.linspace(-1, 1, 200)
for ax, exc, thr, title in [(axes[0], y > u_const, np.full_like(gx, u_const), "(a) Constant threshold"),
                            (axes[1], y > u_x, np.exp(0.3 + gx) * q_eps, r"(b) Threshold $u(x)=Q_x(0.9)$")]:
    ax.plot(x[~exc], y[~exc], ".", ms=2, color=LIGHT)
    ax.plot(x[exc], y[exc], ".", ms=2.5, color=ORANGE, label="exceedances")
    ax.plot(gx, thr, color=BLUE, label="threshold")
    ax.set(title=title, xlabel="covariate $x$", ylim=(-10, 30))
    ax.text(-0.95, 28, f"left half: {exc[x < 0].sum()} exceed\nright half: {exc[x > 0].sum()} exceed",
            fontsize=7, va="top")
axes[0].set_ylabel("$Y$")
axes[1].legend(loc="upper right", fontsize=7)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_thresholds.pdf")
plt.close(fig)

# ===================================================================== Figure 5: covariate-dependent GPD for Dst
print("\n--- Figure 5: tomorrow's strength given today's ---")
same_day = (day.doy.diff().to_numpy()[1:] == 1) | (day.year.diff().to_numpy()[1:] == 1)
xt, yt = strength[:-1][same_day], strength[1:][same_day]  # consecutive days only
print(f"{len(xt)} pairs of consecutive days")


def pinball(beta, X, yv, tau):
    r = yv - X @ beta
    return np.sum(np.maximum(tau * r, (tau - 1) * r))


X = np.column_stack([np.ones_like(xt), xt])
qr = optimize.minimize(pinball, x0=np.array([np.quantile(yt, TAU0), 0.5]), args=(X, yt, TAU0),
                       method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 5000})
a_hat, b_hat = qr.x
u_t = a_hat + b_hat * xt
exc = yt > u_t
zt, xe = yt[exc] - u_t[exc], xt[exc]
print(f"quantile regression: u(x) = {a_hat:.1f} + {b_hat:.3f} x; exceedances {exc.sum()} ({exc.mean():.3f})")


def nll(params, xv, zv, fix_b1=False):
    b0, b1, xi = params
    if fix_b1:
        b1 = 0.0
    sig = np.exp(b0 + b1 * xv / 100)
    t = 1 + xi * zv / sig
    if np.any(t <= 0) or abs(xi) < 1e-8:
        return np.inf
    return np.sum(np.log(sig) + (1 + 1 / xi) * np.log(t))


start = np.array([np.log(zt.mean()), 0.0, 0.2])
fit1 = optimize.minimize(nll, start, args=(xe, zt), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-7,
                                                                                    "maxiter": 10000})
fit0 = optimize.minimize(nll, start, args=(xe, zt, True), method="Nelder-Mead",
                         options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 10000})
b0, b1, xi_c = fit1.x
lr = 2 * (fit0.fun - fit1.fun)
print(f"GPD: log sigma(x) = {b0:.3f} + {b1:.3f} x/100, xi = {xi_c:.3f}; constant sigma: "
      f"sigma = {np.exp(fit0.x[0]):.1f}, xi = {fit0.x[2]:.3f}")
print(f"LR statistic = {lr:.1f}, p = {stats.chi2.sf(lr, 1):.1e}")
for xq in [10, 50, 150]:
    sg = np.exp(b0 + b1 * xq / 100)
    uq = a_hat + b_hat * xq
    print(f"  x = {xq:3d} nT: u(x) = {uq:.0f}, sigma(x) = {sg:.1f}, Q(0.99) = "
          f"{gpd_quantile_tail(0.99, uq, sg, xi_c, TAU0):.0f}, Q(0.999) = {gpd_quantile_tail(0.999, uq, sg, xi_c, TAU0):.0f}")

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
ax.plot(xt[~exc], yt[~exc], ".", ms=1.5, color=LIGHT)
ax.plot(xt[exc], yt[exc], ".", ms=2, color=ORANGE, label="exceedances")
gx = np.linspace(xt.min(), 300, 300)
ug = a_hat + b_hat * gx
sg = np.exp(b0 + b1 * gx / 100)
ax.plot(gx, ug, color=BLUE, label=r"$u(x)=Q_x(0.9)$")
ax.plot(gx, gpd_quantile_tail(0.99, ug, sg, xi_c, TAU0), color=SHADES[1], ls="--", label=r"$Q_x(0.99)$")
ax.plot(gx, gpd_quantile_tail(0.999, ug, sg, xi_c, TAU0), color=SHADES[2], ls=":", label=r"$Q_x(0.999)$")
ax.set(xlim=(-20, 300), ylim=(-20, 450), xlabel=r"today's strength $x=-\min\mathrm{Dst}$ (nT)",
       ylabel="tomorrow's strength (nT)", title="(a) Covariate-dependent tail")
ax.legend(loc="upper left", fontsize=6.5)
resid = np.sort(np.log1p(xi_c * zt / np.exp(b0 + b1 * xe / 100)) / xi_c)
theo = -np.log(1 - (np.arange(1, len(resid) + 1) - 0.5) / len(resid))
ax = axes[1]
ax.plot(theo, resid, ".", ms=2.5, color=BLUE)
ax.plot([0, theo.max()], [0, theo.max()], color=ORANGE, lw=1)
ax.set(xlabel="Exp(1) quantiles", ylabel="model residuals", title="(b) Residual check")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_dst_covariate.pdf")
plt.close(fig)
print("\nwrote figures to", FIG_DIR)
