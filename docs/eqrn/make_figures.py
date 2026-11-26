"""Figures for docs/eqrn/eqrn_summary.tex.

Run from the repository root:  uv run python docs/eqrn/make_figures.py
Writes PDF figures to docs/eqrn/figures/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "figures"
rng = np.random.default_rng(1)

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 150,
})
C_TRUE, C_EMP, C_GPD, C_GREY = "#222222", "#d55e00", "#0072b2", "#9a9a9a"


def gpd_quantile(tau, u, sigma, xi, tau0):
    """Extrapolation formula (eq. 6 in the paper)."""
    r = (1 - tau0) / (1 - tau)
    if abs(xi) < 1e-9:
        return u + sigma * np.log(r)
    return u + sigma / xi * (r**xi - 1)


# ---------------------------------------------------------------------------
# Figure 1: why empirical quantiles fail, and how the shape xi extrapolates
# ---------------------------------------------------------------------------
def fig_extrapolation():
    df = 4                      # |t_4| has a GPD tail with xi = 1/df = 0.25
    n, trials, tau0 = 1000, 100, 0.9
    taus = np.array([0.9, 0.95, 0.99, 0.995, 0.999, 0.9995, 0.9999, 0.99995, 0.99999])
    true_q = stats.t.ppf((1 + taus) / 2, df)

    emp, gpd = [], []
    for _ in range(trials):
        y = np.abs(stats.t.rvs(df, size=n, random_state=rng))
        emp.append(np.quantile(y, taus))
        u = np.quantile(y, tau0)
        z = y[y > u] - u
        xi, _, sigma = stats.genpareto.fit(z, floc=0)
        gpd.append([gpd_quantile(t, u, sigma, xi, tau0) for t in taus])
    emp, gpd = np.mean(emp, axis=0), np.mean(gpd, axis=0)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    x = 1 / (1 - taus)
    a.plot(x, true_q, "-o", color=C_TRUE, ms=3, label="true quantile")
    a.plot(x, emp, "--s", color=C_EMP, ms=3, label="empirical quantile")
    a.plot(x, gpd, ":^", color=C_GPD, ms=3, label=r"GPD extrapolation ($\tau_0=0.9$)")
    a.axvline(n, color=C_GREY, lw=0.8)
    a.text(n * 1.15, 1.5, "$1/(1-\\tau)=n$:\nabout one point\nabove the quantile",
           fontsize=7, color="#555555")
    a.set_xscale("log")
    a.set_xticks(x[[0, 2, 4, 6, 8]])
    a.set_xticklabels(["0.9", "0.99", "0.999", "0.9999", "0.99999"])
    a.set_xlabel(r"probability level $\tau$")
    a.set_ylabel("average estimate")
    a.set_title("(a) $n=1000$ heavy-tailed points, 100 repetitions", fontsize=9)
    a.legend(loc="upper left", fontsize=7.5)

    taus_f = np.logspace(np.log10(1 / (1 - 0.8)), 5, 200)
    tt = 1 - 1 / taus_f
    for xi, ls in [(0.4, "-"), (0.2, "--"), (0.0, "-."), (-0.2, ":")]:
        b.plot(taus_f, [gpd_quantile(t, 0, 1, xi, 0.8) for t in tt], ls, color=C_GPD,
               lw=1.4, alpha=0.4 + 0.6 * (xi + 0.2) / 0.6, label=f"$\\xi={xi:+.1f}$")
    b.set_xscale("log")
    b.set_xticks([5, 100, 1000, 1e4, 1e5])
    b.set_xticklabels(["0.8", "0.99", "0.999", "0.9999", "0.99999"])
    b.set_xlabel(r"probability level $\tau$")
    b.set_ylabel(r"$Q(\tau)$")
    b.set_title(r"(b) $u=0$, $\sigma=1$, $\tau_0=0.8$, different shapes $\xi$", fontsize=9)
    b.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_extrapolation.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: the conditional version - threshold and tail both depend on x
# ---------------------------------------------------------------------------
def fig_conditional():
    df, n, tau0 = 4, 2000, 0.8
    x = rng.uniform(0, 1, n)
    scale = lambda s: 1 + 3 * s**2          # noqa: E731  spread grows with x
    y = scale(x) * np.abs(stats.t.rvs(df, size=n, random_state=rng))
    q_abs = lambda tau: stats.t.ppf((1 + tau) / 2, df)  # noqa: E731

    grid = np.linspace(0, 1, 200)
    u = scale(x) * q_abs(tau0)
    exc = y > u

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a.scatter(x[~exc], y[~exc], s=3, color=C_GREY, alpha=0.5, lw=0, label="below threshold")
    a.scatter(x[exc], y[exc], s=4, color=C_EMP, alpha=0.8, lw=0, label="exceedances")
    a.plot(grid, scale(grid) * q_abs(tau0), color=C_TRUE, lw=1.5, label=r"$Q_x(0.8)$ = threshold $u(x)$")
    a.plot(grid, scale(grid) * q_abs(0.999), "--", color=C_GPD, lw=1.5, label=r"$Q_x(0.999)$")
    a.axhline(np.quantile(y, 0.999), color=C_GPD, lw=0.8, ls=":", label="unconditional 0.999 quantile")
    a.set_ylim(0, 40)
    a.set_xlabel("covariate $x$")
    a.set_ylabel("response $y$")
    a.set_title("(a) data, threshold and a target quantile", fontsize=9)
    a.legend(loc="upper left", fontsize=7, markerscale=3)

    z = y[exc] - u[exc]
    b.scatter(x[exc], z, s=5, color=C_EMP, alpha=0.8, lw=0)
    med = [np.median(z[(x[exc] >= lo) & (x[exc] < lo + 0.1)]) for lo in np.arange(0, 1, 0.1)]
    b.step(np.arange(0, 1.1, 0.1), med + [med[-1]], where="post", color=C_TRUE, lw=1.2,
           label="median excess per bin")
    b.set_xlabel("covariate $x$")
    b.set_ylabel(r"excess $z = y - u(x)$")
    b.set_title("(b) what step 2 sees: only the excesses", fontsize=9)
    b.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_conditional.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_extrapolation()
    fig_conditional()
    print("figures written to", OUT)
