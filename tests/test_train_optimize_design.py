"""``train --optimize-design``: the designs climb the flow's EIG bound along with the flow's training."""

import math
from types import SimpleNamespace
from unittest import mock

import pyro
import pyro.distributions as dist
import pytest
import torch
import torch.distributed as tdist
import yaml

import bedcosmo.train
import bedcosmo.util
from bedcosmo.artifacts import load_designs_array
from bedcosmo.pyro_oed_src import LikelihoodDataset, nf_loss
from bedcosmo.train import Trainer
from bedcosmo.util import init_experiment

SCALE = torch.tensor([2.0, 4.0], dtype=torch.float64)
REGION = (
    torch.tensor([0.05, 0.05], dtype=torch.float64),
    torch.tensor([1.0, 1.0], dtype=torch.float64),
    1.0,
    1.0,
)


class TwoSources:
    """theta_k ~ N(0, 1) seen as y_k ~ N(a_k sqrt(d_k) theta_k, 1), whose posterior is exact.

    EIG(d) = sum_k log(1 + a_k^2 d_k) / 2, so on d_1 + d_2 = 1 the best design is interior.
    """

    cosmo_params = ["t1", "t2"]
    observation_labels = ["y"]
    design_labels = ["d1", "d2"]
    transform_input = False

    def __init__(self, designs):
        self.designs = torch.tensor(designs, dtype=torch.float64)

    def pyro_model(self, design):
        with pyro.plate_stack("plate", design.shape[:-1]):
            theta = [
                pyro.sample(n, dist.Normal(design.new_zeros(()), 1.0)) for n in self.cosmo_params
            ]
            mean = torch.stack(theta, -1) * SCALE * design.sqrt()
            return pyro.sample("y", dist.MultivariateNormal(mean, torch.eye(2, dtype=mean.dtype)))

    @staticmethod
    def posterior(context):
        design, y = context[:, :2], context[:, 2:]
        precision = 1 + SCALE**2 * design
        mean = SCALE * design.sqrt() * y / precision
        return dist.Normal(mean, precision**-0.5).to_event(1)


BEST = torch.tensor([0.40625, 0.59375], dtype=torch.float64)  # equal a_k^2 / (1 + a_k^2 d_k)


@pytest.fixture
def process_group(tmp_path):
    tdist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    yield
    tdist.destroy_process_group()


def _trainer(experiment, tmp_path=None, checkpoint=None, **run_args):
    flow_optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.5)
    trainer = SimpleNamespace(
        experiment=experiment,
        cosmo_exp="toy",
        global_rank=0,
        device="cpu",
        run_path=str(tmp_path),
        checkpoint=checkpoint,
        optimizer=flow_optimizer,
        run_args={
            "design_args": {
                "labels": experiment.design_labels,
                "lower": REGION[0].tolist(),
                "upper": REGION[1].tolist(),
                "sum_lower": 1.0,
                "sum_upper": 1.0,
            },
            "optimize_design": True,
            "optimize_lr": 0.02,
            "optimize_hold_fraction": 0.2,
            "total_steps": 100,
            "initial_lr": 0.5,
            **run_args,
        },
    )
    Trainer._init_design_optimizer(trainer)
    return trainer


def test_design_gradient_is_the_eigs():
    experiment = TwoSources([[0.3, 0.7], [0.8, 0.2]])
    experiment.designs.requires_grad_()
    torch.manual_seed(0)
    samples, context = LikelihoodDataset(experiment, 400_000, device="cpu")[0]
    loss, _, _ = nf_loss(samples, context, TwoSources.posterior, experiment)
    loss.backward()
    expected = 0.5 * SCALE**2 / (1 + SCALE**2 * experiment.designs.detach())
    torch.testing.assert_close(-experiment.designs.grad, expected, rtol=0.02, atol=0)


def test_every_start_climbs_to_the_best_design(process_group, tmp_path):
    experiment = TwoSources([[0.95, 0.05], [0.1, 0.9]])
    trainer = _trainer(experiment, tmp_path, total_steps=300)
    data = LikelihoodDataset(experiment, 2_000, device="cpu")
    torch.manual_seed(0)
    for step in range(300):
        trainer.optimizer.param_groups[0]["lr"] = 0.25 * (1 + math.cos(math.pi * step / 300))
        samples, context = data[0]
        nf_loss(samples, context, TwoSources.posterior, experiment)[0].backward()
        Trainer._step_designs(trainer, step)
        if step < 60:
            assert torch.equal(
                experiment.designs, torch.tensor([[0.95, 0.05], [0.1, 0.9]]).double()
            )
        assert torch.allclose(experiment.designs.sum(-1), torch.ones(2, dtype=torch.float64))
        assert (experiment.designs >= REGION[0] - 1e-9).all()
    torch.testing.assert_close(experiment.designs.detach(), BEST.expand(2, 2), rtol=0, atol=0.02)


def test_data_without_a_design_gradient_is_an_error(process_group, tmp_path):
    trainer = _trainer(TwoSources([[0.5, 0.5]]), tmp_path)
    with pytest.raises(RuntimeError, match="gives no gradient"):
        Trainer._step_designs(trainer, 50)


def test_resume_continues_the_climb(process_group, tmp_path):
    def climb(trainer, steps):
        for step in steps:
            trainer.experiment.designs.grad = torch.tensor([[-1.0, 0.1 * (step % 3)]]).double()
            Trainer._step_designs(trainer, step)

    straight = _trainer(TwoSources([[0.5, 0.5]]), tmp_path)
    climb(straight, range(20, 30))

    stopped = _trainer(TwoSources([[0.5, 0.5]]), tmp_path)
    climb(stopped, range(20, 25))
    stopped.posterior_flow = SimpleNamespace(module=torch.nn.Linear(1, 1))
    stopped.experiment.context_dim = 4
    Trainer.save_checkpoint(stopped, f"{tmp_path}/checkpoint.pt", step=25)

    # A finished run's designs.npz holds later designs; the checkpoint's must win.
    checkpoint = torch.load(f"{tmp_path}/checkpoint.pt", weights_only=False)
    resumed = _trainer(TwoSources([[0.9, 0.1]]), tmp_path, checkpoint=checkpoint, resume_id="run")
    climb(resumed, range(25, 30))
    assert torch.equal(resumed.experiment.designs, straight.experiment.designs)


def test_optimized_designs_replace_a_nominal_start(tmp_path):
    artifacts = tmp_path / "mlruns" / "1" / "run" / "artifacts"
    artifacts.mkdir(parents=True)
    trainer = _trainer(TwoSources([[0.4, 0.6]]), tmp_path)
    trainer.storage_path = str(tmp_path)
    trainer.run_args["design_args"]["input_type"] = "nominal"
    active_run = SimpleNamespace(info=SimpleNamespace(experiment_id="1", run_id="run"))
    with mock.patch.object(bedcosmo.train.mlflow, "active_run", return_value=active_run):
        Trainer._save_design_array(trainer)
    design_args = yaml.safe_load((artifacts / "design_args.yaml").read_text())
    assert design_args["input_type"] == "variable"
    assert load_designs_array(design_args["input_path"]).tolist() == [[0.4, 0.6]]


def test_loading_a_flow_at_other_designs_warns(monkeypatch, tmp_path):
    (tmp_path / "bedcosmo/toy/mlruns/1/run/artifacts/checkpoints").mkdir(parents=True)
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    flow = torch.nn.Linear(1, 1)
    checkpoint = {
        "designs": torch.tensor([[0.3, 0.7]]).double(),
        "input_dim": 2,
        "model_state_dict": flow.state_dict(),
    }
    monkeypatch.setattr(bedcosmo.util, "get_checkpoint", lambda *a: (checkpoint, 5))
    monkeypatch.setattr(bedcosmo.util, "init_nf", lambda *a, **k: flow)
    experiment = TwoSources([[0.4, 0.6], [0.5, 0.5]])
    experiment.name, experiment.context_dim = "toy", 4
    run = SimpleNamespace(info=SimpleNamespace(run_id="run", experiment_id="1"))

    def load():
        return bedcosmo.util.load_model(experiment, 5, run, {"total_steps": 10}, "cpu")

    with pytest.warns(UserWarning, match="trained at designs"):
        load()
    experiment.designs[0] = checkpoint["designs"][0]
    with mock.patch.object(bedcosmo.util.warnings, "warn") as warn:
        load()
    warn.assert_not_called()


@pytest.mark.parametrize(
    "config",
    [
        {
            "cosmo_exp": "num_tracers",
            "cosmo_model": "base",
            "prior_args_path": "prior_args_hrdrag.yaml",
            "design_args_path": "design_args_dr1.yaml",
            "dataset": "dr1",
            "analysis": "bao",
            "likelihood_mode": "scaling",
        },
        {
            "cosmo_exp": "variable_redshift",
            "cosmo_model": "base",
            "prior_args_path": "prior_args_hrdrag.yaml",
            "design_args_path": "design_args.yaml",
        },
        {
            "cosmo_exp": "num_visits",
            "cosmo_model": "bb",
            "prior_args_path": "prior_args_gamma.yaml",
            "design_args_path": "design_args_nominal.yaml",
        },
    ],
    ids=lambda c: c["cosmo_exp"],
)
def test_simulated_data_follow_the_design(config):
    """The data's autograd design gradient matches finite differences at fixed draws."""
    experiment = init_experiment(device="cpu", **config)
    base = experiment.designs[len(experiment.designs) // 2 :][:1].double()

    def summed_data(design):
        experiment.designs = design
        torch.manual_seed(0)
        _, context = LikelihoodDataset(experiment, 16, device="cpu")[0]
        return context[..., design.shape[-1] :].sum()

    design = base.clone().requires_grad_()
    summed_data(design).backward()
    for k in range(base.shape[-1]):
        step = torch.zeros_like(base)
        step[0, k] = h = 1e-4 * base[0, k].item()
        slope = (summed_data(base + step) - summed_data(base - step)) / (2 * h)
        assert slope != 0
        assert design.grad[0, k].item() == pytest.approx(slope.item(), rel=1e-4)
