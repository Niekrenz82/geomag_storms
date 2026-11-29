"""GPD formulas used by EQRN (Pasche & Engelke, 2024).

Tail model above the threshold u = Q_x(tau0):
    P(Y > y | x) = (1 - tau0) * (1 + xi * (y - u) / sigma)^(-1/xi),          y > u
    Q_x(tau)     = u + sigma / xi * [((1 - tau0) / (1 - tau))^xi - 1],       tau > tau0
All numpy functions broadcast and use the exponential limit when |xi| is tiny.
"""

import numpy as np

XI_EPS = 1e-6
XI_SCALE, XI_SHIFT = 0.6, 0.1  # xi = 0.6 tanh(a) + 0.1, so xi lies in (-0.5, 0.7)


def _xi_safe(xi):
    xi = np.asarray(xi, dtype=float)
    return np.where(np.abs(xi) < XI_EPS, XI_EPS, xi)


def gpd_nll(z, sigma, xi):
    """Negative log-likelihood of each GPD excess z >= 0 (inf outside the support)."""
    z, sigma, xi = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (z, sigma, xi)))
    xs = _xi_safe(xi)
    arg = 1 + xs * z / sigma
    with np.errstate(divide="ignore", invalid="ignore"):
        nll = np.where(np.abs(xi) < XI_EPS, np.log(sigma) + z / sigma,
                       np.log(sigma) + (1 + 1 / xs) * np.log(arg))
    return np.where((arg > 0) & (z >= 0), nll, np.inf)


def gpd_survival(z, sigma, xi):
    """P(Z > z) for Z ~ GPD(sigma, xi)."""
    z, sigma, xi = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (z, sigma, xi)))
    xs = _xi_safe(xi)
    arg = np.clip(1 + xs * z / sigma, 0, None)
    with np.errstate(divide="ignore"):
        surv = np.where(np.abs(xi) < XI_EPS, np.exp(-z / sigma), arg ** (-1 / xs))
    return np.where(z < 0, 1.0, surv)


def exceedance_prob(y, u, sigma, xi, tau0):
    """P(Y > y | x) from the GPD tail, valid for y >= u = Q_x(tau0)."""
    return (1 - tau0) * gpd_survival(np.asarray(y) - u, sigma, xi)


def tail_quantile(tau, u, sigma, xi, tau0):
    """Q_x(tau) for tau > tau0 (extrapolation formula, eq. 6 in the paper)."""
    r = (1 - tau0) / (1 - np.asarray(tau, dtype=float))
    xi = np.asarray(xi, dtype=float)
    xs = _xi_safe(xi)
    return u + np.where(np.abs(xi) < XI_EPS, sigma * np.log(r), sigma / xs * (r**xs - 1))


# ---------------------------------------------------------------- network output -> (sigma, xi)
def xi_from_raw(a):
    """Bounded shape: xi = 0.6 tanh(a) + 0.1 in (-0.5, 0.7)."""
    return XI_SCALE * np.tanh(a) + XI_SHIFT


def sigma_from_nu(nu, xi):
    """The network predicts nu = sigma (xi + 1) (orthogonal parametrisation); sigma = nu / (xi + 1)."""
    return nu / (np.asarray(xi) + 1)


# ---------------------------------------------------------------- torch version of the loss (for training)
def gpd_nll_torch(z, sigma, xi, eps=XI_EPS):
    """Mean GPD negative log-likelihood as a differentiable torch loss. Requires z >= 0 and sigma > 0."""
    import torch

    xs = torch.where(xi.abs() < eps, torch.full_like(xi, eps), xi)
    arg = torch.clamp(1 + xs * z / sigma, min=1e-12)
    return (torch.log(sigma) + (1 + 1 / xs) * torch.log(arg)).mean()
