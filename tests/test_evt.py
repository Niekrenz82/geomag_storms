import numpy as np
import pytest
from scipy import stats

from geomag.evt import exceedance_prob, gpd_nll, gpd_nll_torch, gpd_survival, sigma_from_nu, tail_quantile, xi_from_raw

U, TAU0 = 67.0, 0.95


@pytest.mark.parametrize("xi", [-0.3, 1e-9, 0.3])
def test_nll_and_survival_match_scipy(xi):
    z, sigma = np.linspace(0, 50, 11), 20.0
    dist = stats.genpareto(c=xi, scale=sigma)
    assert np.allclose(gpd_nll(z, sigma, xi), -dist.logpdf(z), atol=1e-5)
    assert np.allclose(gpd_survival(z, sigma, xi), dist.sf(z), atol=1e-6)


@pytest.mark.parametrize("xi", [-0.3, 0.0, 0.3])
def test_quantile_and_probability_are_inverse(xi):
    tau = np.array([0.96, 0.99, 0.999, 0.9999])
    q = tail_quantile(tau, U, 25.0, xi, TAU0)
    assert np.allclose(exceedance_prob(q, U, 25.0, xi, TAU0), 1 - tau)


def test_threshold_is_tau0_quantile():
    assert np.isclose(tail_quantile(TAU0, U, 25.0, 0.3, TAU0), U)
    assert np.isclose(exceedance_prob(U, U, 25.0, 0.3, TAU0), 1 - TAU0)


def test_nll_outside_support_is_inf():
    assert np.isinf(gpd_nll(100.0, 10.0, -0.5))  # upper end point is sigma / |xi| = 20


def test_parametrisation():
    xi = xi_from_raw(np.array([-50.0, 0.0, 50.0]))
    assert np.allclose(xi, [-0.5, 0.1, 0.7])
    assert np.isclose(sigma_from_nu(1.3, 0.3), 1.0)


def test_torch_loss_matches_numpy():
    torch = pytest.importorskip("torch")
    z, sigma, xi = np.array([1.0, 5.0, 30.0]), np.array([10.0, 20.0, 15.0]), np.array([0.2, -0.1, 0.4])
    loss = gpd_nll_torch(*(torch.tensor(a) for a in (z, sigma, xi)))
    assert np.isclose(loss.item(), gpd_nll(z, sigma, xi).mean())
