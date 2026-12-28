"""NumVisits.likelihood: the Gaussian magnitudes model that pyro_model samples, grid_calc and nmc score.

The mean depends on theta alone; the diagonal covariance on theta and the visits. Broadcasting
theta (n, 1) against designs (1, D) agrees with every pair evaluated alone, and unnorm_lfunc is
the same density laid out on bayesdesign grids. The magnitude errors are a closed form of a
matched filter over the pixels of a postage stamp, differentiable in the visits.
"""

import contextlib

import numpy as np
import pyro
import pyro.poutine as poutine
import pytest
import torch

from bedcosmo.nmc import optimize_designs
from bedcosmo.num_visits.experiment import s0, sbar
from bedcosmo.util import init_experiment

_MODELS = {
    "bb": ("prior_args_gamma.yaml", "bolometric"),
    "bbtm": ("prior_args_bbtm.yaml", "monochromatic"),
}


@pytest.fixture(scope="module", params=list(_MODELS))
def exp(request):
    prior, norm_mode = _MODELS[request.param]
    return init_experiment(
        cosmo_exp="num_visits",
        prior_args_path=prior,
        design_args_path="design_args_3d.yaml",
        cosmo_model=request.param,
        norm_mode=norm_mode,
        device="cpu",
    )


def _draws(exp, n=5, n_designs=3):
    pyro.set_rng_seed(0)
    with pyro.plate_stack("prior", (n,)):
        params = exp.sample_parameters((n,))  # {name: (n, 1)}
    return params, exp.designs[:n_designs].double()


def test_mean_follows_theta_and_covariance_both(exp):
    params, designs = _draws(exp)
    mean, cov = exp.likelihood({k: v[:, None] for k, v in params.items()}, designs[None])
    assert mean.shape == (5, 1, exp.num_filters)
    assert cov.shape == (5, 3, exp.num_filters, exp.num_filters)


def test_broadcast_matches_every_pair_separately(exp):
    params, designs = _draws(exp)
    mean, cov = exp.likelihood({k: v[:, None] for k, v in params.items()}, designs[None])
    for i in range(5):
        for d in range(3):
            m, c = exp.likelihood({k: v[i : i + 1] for k, v in params.items()}, designs[d : d + 1])
            # _luminosity_distance integrates on a grid spanning the batch's redshifts, so a
            # magnitude moves by ~1e-6 with the batch's contents.
            torch.testing.assert_close(mean[i, 0], m[0], rtol=0, atol=1e-5)
            torch.testing.assert_close(cov[i, d], c[0], rtol=1e-4, atol=0)


def test_pyro_model_samples_from_the_likelihood(exp):
    params, designs = _draws(exp)
    batch = designs[:, None].expand(3, 5, -1)  # (D, n, num_filters)
    data = {k: v[:, 0].expand(3, 5) for k, v in params.items()}
    trace = poutine.trace(poutine.condition(exp.pyro_model, data=data)).get_trace(batch)
    fn = trace.nodes[exp.observation_labels[0]]["fn"]
    mean, cov = exp.likelihood({k: v[None] for k, v in params.items()}, designs[:, None])
    torch.testing.assert_close(fn.loc, mean.expand_as(fn.loc))
    torch.testing.assert_close(fn.covariance_matrix, cov.expand_as(fn.covariance_matrix))


@pytest.mark.parametrize("stacked", [False, True])
def test_unnorm_lfunc_is_the_likelihood_density_on_bayesdesign_grids(exp, stacked):
    from bed.grid import Grid, GridStack

    axes = {"z": np.linspace(0.2, 1.5, 4)}
    if "T" in exp.cosmo_params:
        axes["T"] = np.linspace(4000.0, 9000.0, 3)
        axes["M_ref"] = np.linspace(-21.0, -19.0, 2)
    params = Grid(**axes)
    labels = exp.design_labels
    features = Grid(**{f"y_{b}": np.linspace(20.0, 28.0, 3) for b in labels})
    designs = Grid(**{b: np.array([20.0, 60.0]) for b in labels})
    stack = GridStack(features, designs, params) if stacked else contextlib.nullcontext()
    with stack:
        out = np.asarray(exp.unnorm_lfunc(params, features, designs))
    assert out.shape == tuple(features.shape) + tuple(designs.shape) + tuple(params.shape)

    grids = np.meshgrid(*axes.values(), indexing="ij")
    theta = {k: torch.tensor(g.ravel())[None, :, None] for k, g in zip(axes, grids)}
    nvisits = torch.tensor(
        np.stack(np.meshgrid(*[[20.0, 60.0]] * len(labels), indexing="ij"), -1).reshape(
            -1, len(labels)
        )
    )
    y = torch.tensor(
        np.stack(
            np.meshgrid(*[np.linspace(20.0, 28.0, 3)] * len(labels), indexing="ij"), -1
        ).reshape(-1, len(labels))
    )
    mean, cov = exp.likelihood(theta, nvisits[:, None])
    var = torch.diagonal(cov, dim1=-2, dim2=-1)  # (nD, nP, F)
    log_density = (
        -0.5 * ((y[:, None, None] - mean[None]) ** 2 / var[None]).sum(-1)
        - 0.5 * var.log().sum(-1)[None]
    )
    expected = torch.exp(log_density - log_density.max()).numpy()
    np.testing.assert_allclose(out.reshape(expected.shape), expected, rtol=1e-9, atol=1e-300)


# From bright to undetectable: a cap of 10 mag binds for the faint end, and the last has no flux.
MAGS = torch.tensor([15.0, 20.0, 24.0, 27.0, 30.0, 45.0, float("inf")], dtype=torch.float64)


def _pixel_sum_errors(exp, mags, nvisits, undetected):
    """Matched-filter errors (n_mag, n_design, F) summed over the pixels of each rendered stamp."""
    out = np.empty((len(mags), len(nvisits), exp.num_filters))
    for (i, d, f), _ in np.ndenumerate(out):
        band, n = exp.filters_list[f], nvisits[d, f].item()
        seconds = n * exp.visit_time
        pixels = 10 ** (-0.4 * (mags[i].item() - s0[band])) * seconds * exp._base_img
        variance = (
            pixels
            + sbar[band] * seconds * exp.pixel_scale**2
            + exp.dark_current * seconds
            + exp.read_noise**2 * n * exp.n_exp_per_visit
        )
        snr = (pixels**2).sum() / np.sqrt((pixels**2 * variance).sum()) if pixels.any() else 0.0
        out[i, d, f] = 2.5 / np.log(10) / snr if snr > 0 else undetected
    return out


@pytest.mark.parametrize("cap", [10.0, None])
def test_magnitude_errors_match_a_sum_over_pixels(exp, monkeypatch, cap):
    monkeypatch.setattr(exp, "mag_err_cap", cap)
    designs = torch.stack([torch.ones(exp.num_filters), exp.nominal_design, exp.designs[0]])
    errors = exp._magnitude_errors(MAGS[:, None, None], designs[None].double())
    expected = _pixel_sum_errors(exp, MAGS, designs, undetected=2.5 / np.log(10) / 1e-10)
    if cap is not None:
        assert (expected[:3] < cap).all() and (expected[-2:] > cap).all()
        expected = np.minimum(expected, cap)
    np.testing.assert_allclose(errors.numpy(), expected, rtol=1e-12)


@pytest.mark.parametrize("cap", [10.0, None])
def test_magnitude_error_gradient_matches_finite_differences(exp, monkeypatch, cap):
    monkeypatch.setattr(exp, "mag_err_cap", cap)
    nvisits = (exp.nominal_design * torch.tensor([[[0.1]], [[1.0]]])).expand(2, len(MAGS), -1)
    nvisits = nvisits.double().clone().requires_grad_(True)
    mags = MAGS[:, None]
    (grad,) = torch.autograd.grad(exp._magnitude_errors(mags, nvisits).sum(), nvisits)
    with torch.no_grad():
        h = 1e-4 * nvisits
        up, down = (exp._magnitude_errors(mags, nvisits + s * h) for s in (1, -1))
    assert (grad[:, :3] < 0).all()  # detected: more visits, smaller error
    torch.testing.assert_close(grad, (up - down) / (2 * h), rtol=1e-6, atol=0)


@pytest.mark.parametrize("cap", [10.0, None])
def test_band_without_visits_is_undetected_with_a_finite_gradient(exp, monkeypatch, cap):
    monkeypatch.setattr(exp, "mag_err_cap", cap)
    nvisits = torch.zeros(exp.num_filters, dtype=torch.float64, requires_grad=True)
    errors = exp._magnitude_errors(MAGS[:, None], nvisits)
    (grad,) = torch.autograd.grad(errors.sum(), nvisits)
    undetected = cap if cap is not None else 2.5 / np.log(10) / 1e-10
    torch.testing.assert_close(errors, torch.full_like(errors, undetected))
    torch.testing.assert_close(grad, torch.zeros_like(grad))


def test_optimize_designs_climbs_the_likelihood(exp):
    def sample_prior(n):
        with pyro.plate_stack("prior", (n,)):
            return exp.sample_parameters((n,))

    lower, upper = (torch.tensor(b, dtype=torch.float64) for b in ([50, 80, 170], [90, 120, 290]))

    def climb(max_steps):
        pyro.set_rng_seed(0)  # the same draws, so the two bounds compare
        starts = exp.designs[[0, -1]].double()
        args = (exp.likelihood, sample_prior, starts, lower, upper, 400.0, 400.0)
        return optimize_designs(
            *args, n_outer=100, n_inner=500, chunk_size=250, max_steps=max_steps, step=1000.0
        )

    _, start_bound = climb(0)
    designs, bound = climb(5)
    assert (bound > start_bound).all()
    assert (designs >= lower).all() and (designs <= upper).all()
    torch.testing.assert_close(designs.sum(-1), torch.full((2,), 400.0, dtype=torch.float64))


def test_prior_log_prob_is_the_density_sampled_from(exp):
    def model():
        with pyro.plate("p", 1000):
            return exp.sample_parameters((1000,))

    trace = poutine.trace(model).get_trace()
    trace.compute_log_prob()
    names = exp.cosmo_params
    theta = torch.stack([trace.nodes[name]["value"] for name in names], dim=-1)
    recorded = sum(trace.nodes[name]["log_prob"] for name in names)
    torch.testing.assert_close(exp.prior_log_prob(theta), recorded.to(theta.dtype))
    theta[:, names.index("z")] = -1.0
    assert torch.isneginf(exp.prior_log_prob(theta)).all()
