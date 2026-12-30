"""NumVisits.likelihood: the Gaussian magnitudes model that pyro_model samples, grid_calc and nmc score.

The mean depends on theta alone; the diagonal covariance on theta and the visits. Broadcasting
theta (n, 1) against designs (1, D) agrees with every pair evaluated alone, and unnorm_lfunc is
the same density laid out on bayesdesign grids. The magnitude errors are a closed form of a
matched filter over the pixels of a postage stamp plus a systematic error, differentiable in
the magnitudes and the visits. The galaxies have one size, or an unknown size drawn from the DESI
sizes at their r magnitude, which makes the likelihood a mixture of one Gaussian per size.
"""

import argparse
import contextlib

import numpy as np
import pyro
import pyro.poutine as poutine
import pytest
import torch

from bedcosmo.nmc import optimize_designs
from bedcosmo.num_visits.experiment import (
    DESI_SIZE_FRACTIONS,
    DESI_SIZE_R_MAGS,
    DESI_SIZES,
    s0,
    sbar,
)
from bedcosmo.num_visits.plot_diagnostics import (
    TYPICAL_SIZE_GROUP,
    decompose_errors,
    make_experiment,
)
from bedcosmo.util import (
    add_config_args,
    finalize_train_run_args,
    init_experiment,
    load_train_config,
    parse_extra_args,
    parse_mlflow_params,
)

_MODELS = {
    "bb": ("prior_args_gamma.yaml", "bolometric"),
    "bbtm": ("prior_args_bbtm.yaml", "monochromatic"),
}


def _experiment(cosmo_model, **kwargs):
    prior, norm_mode = _MODELS[cosmo_model]
    return init_experiment(
        cosmo_exp="num_visits",
        prior_args_path=prior,
        design_args_path="design_args_3d.yaml",
        cosmo_model=cosmo_model,
        **{"norm_mode": norm_mode, "device": "cpu", **kwargs},
    )


@pytest.fixture(scope="module", params=list(_MODELS))
def exp(request):
    return _experiment(request.param)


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
    _check_unnorm_lfunc(exp, stacked)


def _check_unnorm_lfunc(exp, stacked):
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
    groups = range(len(DESI_SIZE_FRACTIONS)) if exp.galaxy_sigma == "desi" else [None]
    log_density = []
    for group in groups:
        size = {} if group is None else {"size_group": torch.full((1, 1, 1), group)}
        mean, cov = exp.likelihood({**theta, **size}, nvisits[:, None])
        var = torch.diagonal(cov, dim1=-2, dim2=-1)  # (nD, nP, F)
        log_density.append(
            -0.5 * ((y[:, None, None] - mean[None]) ** 2 / var[None]).sum(-1)
            - 0.5 * var.log().sum(-1)[None]
            + (0.0 if group is None else np.log(DESI_SIZE_FRACTIONS[group]))
        )
    log_density = torch.stack(log_density).logsumexp(0)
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


@pytest.mark.parametrize("cap, sys", [(10.0, 0.0), (None, 0.0), (10.0, 0.005), (None, 0.005)])
def test_magnitude_error_gradient_matches_finite_differences(exp, monkeypatch, cap, sys):
    monkeypatch.setattr(exp, "mag_err_cap", cap)
    monkeypatch.setattr(exp, "mag_err_sys", sys)
    nvisits = (exp.nominal_design * torch.tensor([[[0.1]], [[1.0]]])).expand(2, len(MAGS), -1)
    nvisits = nvisits.double().clone().requires_grad_(True)
    mags = MAGS[:, None]
    (grad,) = torch.autograd.grad(exp._magnitude_errors(mags, nvisits).sum(), nvisits)
    with torch.no_grad():
        h = 1e-4 * nvisits
        up, down = (exp._magnitude_errors(mags, nvisits + s * h) for s in (1, -1))
    assert (grad[:, :3] < 0).all()  # detected: more visits, smaller error
    torch.testing.assert_close(grad, (up - down) / (2 * h), rtol=1e-6, atol=0)


@pytest.mark.parametrize("cap, sys", [(10.0, 0.0), (None, 0.0), (10.0, 0.005), (None, 0.005)])
def test_band_without_visits_is_undetected_with_a_finite_gradient(exp, monkeypatch, cap, sys):
    monkeypatch.setattr(exp, "mag_err_cap", cap)
    monkeypatch.setattr(exp, "mag_err_sys", sys)
    mags = MAGS[:, None].clone().requires_grad_(True)
    nvisits = torch.zeros(exp.num_filters, dtype=torch.float64, requires_grad=True)
    errors = exp._magnitude_errors(mags, nvisits)
    undetected = cap if cap is not None else 2.5 / np.log(10) / 1e-10
    torch.testing.assert_close(errors, torch.full_like(errors, undetected))
    for grad in torch.autograd.grad(errors.sum(), (mags, nvisits)):
        torch.testing.assert_close(grad, torch.zeros_like(grad))


def test_default_errors_are_those_of_a_2_arcsec_galaxy_without_systematics(exp):
    errors = exp._magnitude_errors(
        torch.tensor([[18.0], [24.0], [28.0]], dtype=torch.float64), exp.nominal_design
    )
    # From 0.15.0, before the size and the systematic error were settings (u, g, r).
    expected = [
        [0.001032696446558509, 0.0002727151557075048, 0.0002443632344806402],
        [0.21645508465333677, 0.04903478374242086, 0.05123841426678969],
        [8.60990598960177, 1.9484870096728948, 2.0381081282267237],
    ]
    np.testing.assert_allclose(errors.numpy(), expected, rtol=1e-10)


def test_smaller_galaxies_have_smaller_errors_when_faint():
    mags = torch.tensor([[24.0], [26.0]], dtype=torch.float64)
    errors = []
    for sigma in (2.0, 1.0, 0.5, 0.25):
        exp = _experiment("bb", galaxy_sigma=sigma)
        errors.append(exp._magnitude_errors(mags, exp.nominal_design))
    assert (torch.stack(errors).diff(dim=0) < 0).all()


SYS = 0.005


@pytest.fixture
def exp_sys(exp, monkeypatch):
    monkeypatch.setattr(exp, "mag_err_sys", SYS)
    return exp


def test_systematic_error_adds_in_quadrature(exp, monkeypatch):
    mags = torch.tensor([[14.0], [18.0], [22.0], [25.0]], dtype=torch.float64)
    photon = exp._magnitude_errors(mags, exp.nominal_design)
    monkeypatch.setattr(exp, "mag_err_sys", SYS)
    errors = exp._magnitude_errors(mags, exp.nominal_design)
    torch.testing.assert_close(errors, (photon**2 + SYS**2).sqrt(), rtol=1e-12, atol=0)
    assert (photon[0] < 0.1 * SYS).all()  # bright: the systematic error dominates
    torch.testing.assert_close(errors[0], torch.full_like(errors[0], SYS), rtol=5e-3, atol=0)


def test_systematic_error_does_not_shrink_with_visits(exp_sys):
    mags = torch.tensor([[18.0], [22.0]], dtype=torch.float64)
    few, many = (exp_sys._magnitude_errors(mags, exp_sys.nominal_design * k) for k in (1, 100))
    assert (many > SYS).all()
    # Only the photon and sky part falls as 1 / sqrt(visits).
    torch.testing.assert_close(many**2 - SYS**2, (few**2 - SYS**2) / 100, rtol=1e-8, atol=0)


def test_cap_bounds_the_error_with_its_systematic_part(exp, monkeypatch):
    monkeypatch.setattr(exp, "mag_err_cap", 0.1)
    monkeypatch.setattr(exp, "mag_err_sys", 0.08)
    mags = torch.tensor([[14.0], [30.0], [float("inf")]], dtype=torch.float64)
    errors = exp._magnitude_errors(mags, exp.nominal_design)
    assert (errors[0] < 0.1).all()
    torch.testing.assert_close(errors[1:], torch.full_like(errors[1:], 0.1))
    monkeypatch.setattr(exp, "mag_err_sys", 0.2)  # above the cap on its own
    errors = exp._magnitude_errors(mags, exp.nominal_design)
    torch.testing.assert_close(errors, torch.full_like(errors, 0.1))


def test_gradients_in_magnitudes_are_finite_and_match_finite_differences(exp_sys):
    mags = MAGS[:, None].expand(-1, exp_sys.num_filters).clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(
        exp_sys._magnitude_errors(mags, exp_sys.nominal_design).sum(), mags
    )
    with torch.no_grad():
        up, down = (
            exp_sys._magnitude_errors(mags + h, exp_sys.nominal_design) for h in (1e-4, -1e-4)
        )
    assert (grad[:3] > 0).all()  # detected: fainter, larger error
    torch.testing.assert_close(grad, (up - down) / 2e-4, rtol=1e-6, atol=0)


@pytest.fixture(scope="module")
def exp_desi():
    return _experiment("bb", galaxy_sigma="desi", mag_err_sys=SYS)


COLORS = torch.tensor([1.3, 0.4, 0.0], dtype=torch.float64)  # u - r, g - r, r - r


def test_size_prior_table_is_ordered_and_normalized():
    sizes = np.array(DESI_SIZES)
    assert sizes.shape == (len(DESI_SIZE_R_MAGS), len(DESI_SIZE_FRACTIONS))
    assert (np.diff(sizes, axis=1) > 0).all() and (np.diff(DESI_SIZE_R_MAGS) > 0).all()
    assert sum(DESI_SIZE_FRACTIONS) == pytest.approx(1.0)
    # The typical group straddles the median.
    below = sum(DESI_SIZE_FRACTIONS[:TYPICAL_SIZE_GROUP])
    assert below < 0.5 < below + DESI_SIZE_FRACTIONS[TYPICAL_SIZE_GROUP]


@pytest.mark.parametrize(
    "r_mag, row",
    [
        (15.0, DESI_SIZES[0]),  # constant beyond the ends of the table
        (DESI_SIZE_R_MAGS[2], DESI_SIZES[2]),
        (np.mean(DESI_SIZE_R_MAGS[3:5]), np.mean(DESI_SIZES[3:5], axis=0)),
        (30.0, DESI_SIZES[-1]),
    ],
)
def test_desi_errors_are_those_of_each_size_at_the_r_magnitude(exp_desi, r_mag, row):
    mags = r_mag + COLORS
    errors = exp_desi._magnitude_errors(mags, exp_desi.nominal_design)
    assert errors.shape == (len(DESI_SIZE_FRACTIONS), exp_desi.num_filters)
    for group in (1, 4, 8):
        fixed = _experiment("bb", galaxy_sigma=float(row[group]), mag_err_sys=SYS)
        torch.testing.assert_close(
            errors[group], fixed._magnitude_errors(mags, fixed.nominal_design), rtol=1e-6, atol=0
        )


def test_stamp_moments_are_those_of_the_rendered_stamp(exp_desi):
    sizes = [0.02, 0.3, 1.0, 8.66]
    stamps = exp_desi._render_stamps(sizes)
    m2, m3 = exp_desi._stamp_moments(torch.tensor(sizes, dtype=torch.float64))
    np.testing.assert_allclose(m2, (stamps**2).sum((1, 2)), rtol=1e-6)
    np.testing.assert_allclose(m3, (stamps**3).sum((1, 2)), rtol=1e-6)


def test_size_groups_stay_in_front_of_the_magnitudes_and_visits(exp_desi):
    mags = torch.tensor([18.2, 21.7, 23.9, float("inf")])[:, None].double() + COLORS
    designs = exp_desi.designs[:3].double()
    errors = exp_desi._magnitude_errors(mags[:, None], designs[None])
    own = torch.tensor([0, 3, 8, 2])[:, None]  # one size for each source
    chosen = exp_desi._magnitude_errors(mags, exp_desi.nominal_design, own)
    for i in range(4):
        # Visits with a batch axis that the magnitudes lack.
        torch.testing.assert_close(errors[:, i], exp_desi._magnitude_errors(mags[i], designs))
        for d in range(3):
            pair = exp_desi._magnitude_errors(mags[i], designs[d])
            torch.testing.assert_close(errors[:, i, d], pair)
        every = exp_desi._magnitude_errors(mags[i], exp_desi.nominal_design)
        torch.testing.assert_close(chosen[i], every[own[i, 0]])


def test_desi_size_gradients_match_finite_differences(exp_desi):
    r_mags = torch.tensor([16.0, 20.0, 21.7, 23.2, 24.0, 27.0], dtype=torch.float64)
    mags = (r_mags[:, None] + COLORS).requires_grad_(True)
    nvisits = exp_desi.nominal_design.expand(len(mags), -1).clone().requires_grad_(True)

    def total(mags, nvisits):
        return exp_desi._magnitude_errors(mags, nvisits).sum((0, 2))

    grads = torch.autograd.grad(total(mags, nvisits).sum(), (mags, nvisits))
    for wrt, grad, h in ((0, grads[0], 1e-4), (1, grads[1], 1e-2)):
        for f in range(exp_desi.num_filters):
            step = h * torch.eye(exp_desi.num_filters, dtype=torch.float64)[f]
            with torch.no_grad():
                up, down = (
                    total(mags + s * (wrt == 0), nvisits + s * (wrt == 1)) for s in (step, -step)
                )
            torch.testing.assert_close(grad[:, f], (up - down) / (2 * h), rtol=1e-5, atol=1e-10)


def test_desi_size_gradients_are_finite_for_a_source_without_flux(exp_desi):
    mags = torch.full((exp_desi.num_filters,), float("inf"), dtype=torch.float64)
    mags.requires_grad_(True)
    (grad,) = torch.autograd.grad(
        exp_desi._magnitude_errors(mags, exp_desi.nominal_design).sum(), mags
    )
    torch.testing.assert_close(grad, torch.zeros_like(grad))


def test_desi_likelihood_is_a_mixture_over_the_size_groups(exp_desi):
    params, designs = _draws(exp_desi)
    params = {k: v[:, None] for k, v in params.items()}
    mean, cov, log_weights = exp_desi.likelihood(params, designs[None])
    np.testing.assert_allclose(log_weights.exp(), DESI_SIZE_FRACTIONS)
    assert cov.shape == (len(DESI_SIZE_FRACTIONS), 5, 3, exp_desi.num_filters, exp_desi.num_filters)
    for group in (0, 5):
        size = {"size_group": torch.full((5, 1, 1), group)}
        mean_k, cov_k = exp_desi.likelihood({**params, **size}, designs[None])
        torch.testing.assert_close(mean_k, mean)
        torch.testing.assert_close(cov_k, cov[group])


def test_pyro_model_draws_each_galaxy_a_size(exp_desi):
    pyro.set_rng_seed(0)
    n = 20_000
    trace = poutine.trace(exp_desi.pyro_model).get_trace(exp_desi.nominal_design.expand(n, 1, -1))
    group = trace.nodes["size_group"]["value"]
    assert group.shape == (n, 1)
    drawn = np.bincount(group.ravel(), minlength=len(DESI_SIZE_FRACTIONS)) / n
    np.testing.assert_allclose(drawn, DESI_SIZE_FRACTIONS, atol=4 * 0.5 / n**0.5)
    fn = trace.nodes[exp_desi.observation_labels[0]]["fn"]
    z = trace.nodes["z"]["value"]
    mean, cov = exp_desi.likelihood(
        {"z": z[..., None], "size_group": group[..., None]}, exp_desi.nominal_design
    )
    torch.testing.assert_close(fn.loc, mean)
    torch.testing.assert_close(fn.covariance_matrix, cov)


def test_unnorm_lfunc_averages_over_the_sizes(exp_desi):
    _check_unnorm_lfunc(exp_desi, stacked=True)


@pytest.mark.parametrize(
    "kwargs", [{"galaxy_sigma": 0.0}, {"galaxy_sigma": "sdss"}, {"mag_err_sys": -0.01}]
)
def test_unphysical_noise_settings_raise(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        _experiment("bb", **kwargs)


def test_desi_size_needs_an_r_band():
    with pytest.raises(ValueError, match="r magnitude"):
        make_experiment(5000.0, ["u", "g"], galaxy_sigma="desi")


@pytest.mark.parametrize(
    "yaml_sigma, argv, expected",
    [
        (2.0, [], (2.0, 0.0)),
        (2.0, ["--galaxy-sigma", "0.5", "--mag-err-sys", "0.005"], (0.5, 0.005)),
        (2.0, ["--galaxy-sigma", "desi"], ("desi", 0.0)),
        ("desi", [], ("desi", 0.0)),
        ("desi", ["--galaxy-sigma", "0.5"], (0.5, 0.0)),
    ],
)
def test_train_args_and_cli_flags_reach_the_noise_model(yaml_sigma, argv, expected):
    config = load_train_config("num_visits", "bb")
    assert config["galaxy_sigma"] == 2.0
    config["galaxy_sigma"] = yaml_sigma
    parser = argparse.ArgumentParser()
    add_config_args(parser, config, skip_keys=set())
    args, unknown = parser.parse_known_args(argv)
    run_args = finalize_train_run_args(vars(args), config, unknown_argv=unknown)
    noise = {k: run_args[k] for k in ("galaxy_sigma", "mag_err_sys", "mag_err_cap")}
    exp = _experiment("bb", **noise)
    assert (exp.galaxy_sigma, exp.mag_err_sys) == expected
    # A saved run comes back from MLflow as strings; eval and grid parse their own flags.
    reloaded = parse_mlflow_params({k: str(v) for k, v in noise.items()})
    assert reloaded["galaxy_sigma"] == expected[0]
    if "--galaxy-sigma" in argv:
        assert parse_extra_args(argv)["galaxy_sigma"] == expected[0]


def test_misspelled_size_is_rejected_on_the_command_line(capsys):
    parser = argparse.ArgumentParser()
    add_config_args(parser, {"galaxy_sigma": 2.0}, skip_keys=set())
    with pytest.raises(SystemExit):
        parser.parse_args(["--galaxy-sigma", "dessi"])
    assert "--galaxy-sigma" in capsys.readouterr().err


# The decomposition renders each galaxy's stamp; the DESI errors use its moments in closed form.
@pytest.mark.parametrize("galaxy_sigma, rtol", [(0.5, 1e-10), ("desi", 1e-6)])
def test_diagnostic_decomposition_adds_up_to_the_magnitude_errors(galaxy_sigma, rtol):
    exp = _experiment("bb", galaxy_sigma=galaxy_sigma, mag_err_sys=SYS)
    parts = decompose_errors(exp, np.array([0.02, 0.1, 0.3]))
    errors = exp._magnitude_errors(
        torch.tensor(parts["mags"]), exp.nominal_design, TYPICAL_SIZE_GROUP
    )
    np.testing.assert_allclose(parts["sigma_mag"], errors.numpy(), rtol=rtol)
    np.testing.assert_allclose(parts["frac_sys"], (SYS / errors.numpy()) ** 2, rtol=2 * rtol)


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
