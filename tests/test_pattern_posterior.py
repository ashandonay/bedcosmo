"""Mixed posterior scores, gradients, atoms and independent checkpoint recovery."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from bedcosmo.nmc import FlowProposal, vnmc_eig
from bedcosmo.num_visits.empirical.joint_prior_flow import JointPriorFlow, build_flow
from bedcosmo.num_visits.empirical.pattern_posterior import PatternPosterior, pattern_prior_spec
from bedcosmo.num_visits.empirical.sed_prior import (
    EmpiricalSedPrior,
    resolve_prior_dir,
    resolve_runtime_prior_root,
    snapshot_sed_prior,
)
from bedcosmo.util import build_nf_init_config_from_run_args, init_nf, parse_bool_arg


@pytest.mark.parametrize("set_scratch", [True, False])
def test_default_joint_prior_uses_current_scratch(monkeypatch, tmp_path, set_scratch):
    config_path = Path(__file__).resolve().parents[1] / "experiments/num_visits/prior_args_joint.yaml"
    config = yaml.safe_load(config_path.read_text())
    if set_scratch:
        monkeypatch.setenv("SCRATCH", str(tmp_path))
        scratch = tmp_path
    else:
        monkeypatch.delenv("SCRATCH", raising=False)
        scratch = Path.home() / "scratch"
    expected = (scratch / "bedcosmo/num_visits/empirical_prior/desi8").resolve()
    assert resolve_prior_dir(config) == expected
    assert resolve_runtime_prior_root(prior_dir=config["prior_dir"]) == expected


def test_explicit_false_cli_boolean():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--transform-input", type=parse_bool_arg, nargs="?", const=True, default=True
    )
    assert parser.parse_args(["--transform-input", "false"]).transform_input is False
    assert parser.parse_args(["--transform-input"]).transform_input is True
    assert parser.parse_args([]).transform_input is True
    with pytest.raises(SystemExit):
        parser.parse_args(["--transform-input", "typo"])


@pytest.fixture
def prior(tmp_path):
    torch.set_num_threads(1)
    config = {"hidden": [8, 8], "transforms": 2, "bins": 4}
    metadata = {
        "patterns": np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [0, 0, 1]], dtype=bool),
        "counts": np.array([10, 20, 30, 1]),
        "atomic": np.array([False, False, False, True]),
        "atomic_rows": np.array([[0, 0, 0, 0, 0]] * 3 + [[0, 0, 1, 5, 1.0]]),
        "lower": np.array([0.0, 0.0]),
        "upper": np.array([10.0, 2.0]),
        "feature_names": ["a1", "a2", "a3", "log_c_scale", "z"],
        "flow_config": config,
        "build_provenance": {
            "template": {"template_param": "test.param"},
            "coefficient_scale": {"runtime_flux_unit_scale_cgs": 1e-17},
        },
    }
    groups = {
        m: {
            "flow": build_flow(m + 1, 3, config).eval(),
            "mu": np.zeros(m + 1),
            "std": np.ones(m + 1),
            "history": [1.0],
        }
        for m in [1, 2, 3]
    }
    model = JointPriorFlow(metadata, groups)
    model.save(tmp_path / "joint_spline_prior.pt")
    return model


class StandardGaussian(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, context):
        return torch.distributions.Independent(
            torch.distributions.Normal(
                context.new_zeros((*context.shape[:-1], self.dim)),
                context.new_ones((*context.shape[:-1], self.dim)),
            ),
            1,
        )


def test_same_reference_measure_and_jacobian_as_prior(prior):
    posterior = PatternPosterior(
        pattern_prior_spec(prior), 12, hidden=8, layers=1, transforms=1, bins=4, prior=prior
    )
    for key in posterior.face_flows:
        posterior.face_flows[key] = StandardGaussian(int(key) + 1)
    rows = torch.tensor(prior.sample(1500, seed=19), dtype=torch.float64)
    context = torch.zeros(12, dtype=torch.float64)
    scores = posterior(context).log_prob(rows)
    np.testing.assert_allclose(scores.detach(), prior.log_prob(rows.numpy()), atol=2e-5, rtol=2e-5)
    atomic = torch.tensor(prior.metadata["atomic_rows"][-1:], dtype=torch.float64)
    assert posterior(context).log_prob(atomic).item() == pytest.approx(np.log(1 / 61))
    invalid = atomic.clone()
    invalid[:, -1] += 0.1
    assert torch.isneginf(posterior(context).log_prob(invalid)).all()
    unknown = torch.tensor([[0.5, 0, 0.5, 5, 1]], dtype=torch.float64)
    assert torch.isneginf(posterior(context).log_prob(unknown)).all()
    samples = posterior(context).sample((1000,))
    assert samples.shape == (1000, 5)
    torch.testing.assert_close(samples[:, :3].sum(-1), torch.ones(1000, dtype=torch.float64))
    assert torch.isfinite(posterior(context).log_prob(samples)).all()
    for row in samples:
        assert tuple((row[:3] > 0).tolist()) in prior.lookup


def test_all_branches_receive_gradients_and_checkpoint_rebuild(prior):
    spec = pattern_prior_spec(prior)
    args = {
        "flow_type": "MaskNSF",
        "pattern_prior_spec": spec,
        "transform_input": False,
        "cond_hidden_size": 8,
        "cond_n_layers": 1,
        "n_transforms": 1,
        "spline_bins": 4,
    }
    posterior = init_nf(args, 5, 12, device="cpu", seed=5, pattern_prior=prior)
    # Deliberately omit two face groups and all atoms from the batch.
    rows = torch.tensor([[0.2, 0.3, 0.5, 5, 1]] * 10, dtype=torch.float64)
    context = torch.ones(10, 12, dtype=torch.float64)
    scores = posterior(context).log_prob(rows)
    (-scores.mean()).backward()
    for name, param in posterior.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name
        else:
            assert param.grad is None, name
    restored = init_nf(build_nf_init_config_from_run_args(args), 5, 12, device="cpu")
    restored.load_state_dict(posterior.state_dict())
    torch.testing.assert_close(restored(context).log_prob(rows), scores)
    assert restored(context).sample((3,)).shape == (3, 10, 5)
    transformed = init_nf({**args, "transform_input": True}, 5, 12, device="cpu")
    transformed.load_state_dict(posterior.state_dict())
    torch.testing.assert_close(transformed(context).log_prob(rows), scores)


def test_joint_prior_pool_snapshot_and_frozen_source_resolution(prior, tmp_path):
    (tmp_path / "templates").mkdir()
    (tmp_path / "templates/test.param").write_text("1 component.dat 1.0\n")
    (tmp_path / "templates/component.dat").write_text("1000 1\n14000 1\n")
    (tmp_path / "build_provenance.json").write_text("{}")
    np.savez(tmp_path / "joint_kde_fit.npz", training_rows=prior.sample(100))
    args = {
        "density_type": "joint_pattern_flow",
        "prior_dir": str(tmp_path),
        "template_param": "test.param",
    }
    dest = tmp_path / "run/artifacts"
    snapshot_sed_prior(args, dest)
    frozen = resolve_runtime_prior_root(artifacts_dir=dest, prior_dir=tmp_path / "missing")
    assert frozen == dest / "empirical"
    loaded = EmpiricalSedPrior.from_joint_path(
        frozen / "joint_spline_prior.pt", pool_size=1000, device="cpu"
    )
    assert loaded.parameterization == "weights"
    assert loaded.uses_flow_prior()
    rows = loaded.sample_batch(1000)
    assert rows.shape == (1000, 5)
    assert torch.isfinite(loaded.log_prob(rows, use_flow=True)).all()
    assert loaded.rows_to_param_dict(rows[:10], loaded.feature_names, (10,))["z"].shape == (10, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_joint_prior_on_gpu_matches_cpu(prior, tmp_path):
    rows = prior.sample(4000, seed=3)
    scores, central = prior.log_prob(rows), prior.central_row()
    ids, groups, jacobian = prior.gaussianize(rows)
    on_gpu = JointPriorFlow.load(tmp_path / "joint_spline_prior.pt").to("cuda")
    np.testing.assert_allclose(on_gpu.log_prob(rows), scores, atol=1e-3)
    np.testing.assert_allclose(on_gpu.gaussianize(rows)[2], jacobian, atol=1e-3)
    np.testing.assert_allclose(on_gpu.degaussianize(ids, groups), rows, atol=1e-3)
    np.testing.assert_allclose(on_gpu.central_row(), central, atol=1e-5)
    # Same density: means agree within 5 standard errors.
    drawn = on_gpu.sample(4000, seed=3)
    error = np.sqrt((rows.var(axis=0) + drawn.var(axis=0)) / 4000)
    assert (np.abs(drawn.mean(axis=0) - rows.mean(axis=0)) < 5 * error).all()


def test_central_row_is_the_most_common_continuous_pattern(prior):
    row = prior.central_row()
    assert (row[:3] > 0).all() and np.isclose(row[:3].sum(), 1)  # pattern [1, 1, 1], 30 of 61
    assert np.isfinite(prior.log_prob(row[None])).all()
    prior.metadata["counts"][-1] = 100
    atom_heavy = JointPriorFlow(prior.metadata, prior.groups)
    np.testing.assert_array_equal(atom_heavy.central_row(), row)  # never the atom


def test_colocated_joint_prior_snapshots_its_own_template_bank(prior, tmp_path):
    joint = tmp_path / "joint_prior"
    (joint / "templates").mkdir(parents=True)
    (tmp_path / "templates").mkdir()
    (tmp_path / "templates/test.param").write_text("1 old.dat 1.0\n")
    (joint / "templates/test.param").write_text("1 new.dat 1.0\n")
    (joint / "templates/new.dat").write_text("1000 1\n14000 1\n")
    (joint / "build_provenance.json").write_text('{"kind": "joint"}')
    np.savez(joint / "joint_kde_fit.npz", training_rows=prior.sample(100))
    args = {
        "density_type": "joint_pattern_flow",
        "prior_dir": str(tmp_path),
        "template_param": "test.param",
    }
    dest = tmp_path / "run/artifacts"
    snapshot_sed_prior(args, dest)
    frozen = dest / "empirical"
    assert (frozen / "joint_spline_prior.pt").read_bytes() == (
        tmp_path / "joint_spline_prior.pt"
    ).read_bytes()
    assert (frozen / "templates/test.param").read_text() == "1 new.dat 1.0\n"
    assert (frozen / "build_provenance.json").read_text() == '{"kind": "joint"}'


def test_num_visits_physical_forward_model_and_joint_eig_terms(prior, tmp_path, monkeypatch):
    import pyro

    from bedcosmo.evaluate import Evaluator
    from bedcosmo.num_visits import NumVisits
    from bedcosmo.pyro_oed_src import LikelihoodDataset, nf_loss
    from scripts.create_run import _parse_args, _snapshot_prior_args, _snapshot_sed_prior

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    monkeypatch.setattr(
        "sys.argv",
        ["create_run.py", "--cosmo-exp", "num_visits", "--cosmo-model", "empirical",
         "--prior", "desi3", "--prior-pool-size", "1000"],
    )
    root = tmp_path / "bedcosmo/num_visits/empirical_prior/desi3"
    (root / "templates").mkdir(parents=True)
    (tmp_path / "joint_spline_prior.pt").rename(root / "joint_spline_prior.pt")
    (root / "build_provenance.json").write_text("{}")
    np.savez(root / "joint_kde_fit.npz", training_rows=prior.sample(100))
    (root / "templates/test.param").write_text("1 c1.dat 1.0\n2 c2.dat 1.0\n3 c3.dat 1.0\n")
    for i in range(1, 4):
        np.savetxt(root / f"templates/c{i}.dat", np.array([[900.0, 1.0], [15000.0, 1.0]]))
    artifacts = tmp_path / "run/artifacts"
    artifacts.mkdir(parents=True)
    cli = _parse_args()
    _snapshot_prior_args(cli, str(tmp_path), artifacts)
    _snapshot_sed_prior(cli, artifacts)
    args = yaml.safe_load((artifacts / "prior_args.yaml").read_text())
    root.rename(root.with_name("moved"))
    experiment = NumVisits(
        prior_args=args,
        artifacts_dir=artifacts,
        design_args={"input_type": "nominal"},
        cosmo_model="empirical",
        device="cpu",
        transform_input=False,
    )
    assert experiment.cosmo_params == prior.metadata["feature_names"]
    assert Path(experiment.sed_prior.path) == artifacts / "empirical/joint_spline_prior.pt"
    assert experiment.prior_args["parameters"]["z"]["plot"] == {"lower": 0.0, "upper": 2.0}
    rows = experiment.sed_prior.sample_batch(100)
    fractions, log_s, z = experiment._empirical_rows_to_physical(rows, (100,))
    torch.testing.assert_close(fractions, rows[:, :3])
    torch.testing.assert_close(log_s, rows[:, 3])
    torch.testing.assert_close(z, rows[:, 4])
    # The forward model gets new rows on every call, across the 1000-row pool's refills. Only the
    # atom's row, the prior's own point mass, repeats.
    drawn = [tuple(r) for r in rows.tolist()]
    for _ in range(3):
        samples = LikelihoodDataset(
            experiment, n_particles_per_device=500, designs=experiment.nominal_design[None],
            device="cpu", evaluation=True,
        )[0][0]
        drawn += [tuple(r) for r in samples.reshape(-1, 5).tolist()]
    atom = tuple(prior.metadata["atomic_rows"][-1])
    continuous = [r for r in drawn if r != atom]
    assert len(drawn) == 1600 and len(set(continuous)) == len(continuous) > 1000
    traced = pyro.poutine.trace(experiment.pyro_model).get_trace(experiment.nominal_design)
    assert torch.isfinite(traced.nodes["magnitudes"]["value"]).all()
    spec = pattern_prior_spec(prior)
    guide = PatternPosterior(spec, 12, hidden=8, layers=1, transforms=1, bins=4, prior=prior)
    samples = rows.reshape(100, 1, 5)
    context = experiment.nominal_context.expand(100, 1, 12).contiguous()
    loss, entropy, terms = nf_loss(samples, context, guide, experiment)
    assert torch.isfinite(loss) and torch.isfinite(entropy).all()
    # nmc --proposal-run: the prior and the flow score the same rows, atoms included, each on the
    # measure of its row's pattern, so any flow over the prior's patterns gives finite weights.
    torch.testing.assert_close(
        experiment.prior_log_prob(samples), torch.as_tensor(prior.log_prob(rows.numpy()))[:, None]
    )
    lower, upper, _ = vnmc_eig(
        experiment.likelihood,
        lambda n: {k: v.reshape(n, 1) for k, v in experiment.sample_parameters((n,)).items()},
        experiment.prior_log_prob,
        FlowProposal(experiment, guide),
        experiment.nominal_design.reshape(1, -1),
        50,
        64,
        640,
    )
    assert torch.isfinite(lower).all() and torch.isfinite(upper).all()
    assert lower.mean() < upper.mean()
    dataset = object.__new__(LikelihoodDataset)
    dataset.experiment = experiment
    scores = dataset._compute_prior_log_probs(samples, None)["joint"]
    torch.testing.assert_close(scores, experiment.sed_prior.log_prob(samples, use_flow=True))
    assert torch.isfinite((-scores - terms).mean())
    evaluator = object.__new__(Evaluator)
    evaluator.experiment = SimpleNamespace(prior_args=args, cosmo_params=experiment.cosmo_params)
    assert evaluator._normalize_marginal_subsets(None) == []
    with pytest.raises(ValueError, match="k-NN"):
        evaluator._normalize_marginal_subsets([["z"]])


@pytest.mark.parametrize(
    ("density", "posterior"), [("joint_pattern_flow", "MaskNSF"), ("kde", "NSF")]
)
def test_train_attach_chooses_posterior_from_frozen_prior(tmp_path, monkeypatch, density, posterior):
    import mlflow

    from bedcosmo.train import Trainer

    original_tracking_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"file:{tmp_path}/mlruns")
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr("torch.distributed.broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(Trainer, "_broadcast_variables", lambda self, tensors: None)
    experiment = mlflow.set_experiment("empirical")
    run = mlflow.MlflowClient().create_run(experiment.experiment_id)
    artifacts = Path(run.info.artifact_uri.removeprefix("file://"))
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "prior_args.yaml").write_text(f"density_type: {density}\n")
    trainer = Trainer.__new__(Trainer)
    trainer.global_rank = 0
    trainer.device = "cpu"
    trainer.storage_path = str(tmp_path)
    trainer.mlflow_exp = "empirical"
    trainer.run_args = {
        "attach_run_id": run.info.run_id,
        "cosmo_model": "empirical",
        "flow_type": "auto",
        "n_particles_per_device": 1,
    }
    try:
        trainer._init_run()
        assert trainer.run_args["flow_type"] == posterior
        assert mlflow.get_run(run.info.run_id).data.params["flow_type"] == posterior
    finally:
        mlflow.end_run()
        mlflow.set_tracking_uri(original_tracking_uri)


def test_pattern_loss_uses_saved_transform_once(prior):
    from bedcosmo.pyro_oed_src import nf_loss

    posterior = PatternPosterior(
        pattern_prior_spec(prior), 12, hidden=8, layers=1, transforms=1, bins=4, prior=prior
    )
    rows = torch.tensor(prior.sample(12, seed=31), dtype=torch.float64).reshape(6, 2, 5)
    context = torch.zeros(6, 2, 12, dtype=torch.float64)
    experiment = SimpleNamespace(transform_input=True, internal_prior_transform=True)
    _, _, losses = nf_loss(rows, context, posterior, experiment)
    expected = -posterior(context.reshape(-1, 12)).log_prob(rows.reshape(-1, 5))
    torch.testing.assert_close(losses.reshape(-1), expected)
