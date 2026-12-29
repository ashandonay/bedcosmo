"""``submit.sh vnmc``: a training job, then an nmc job that proposes from its flow."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent

# create_run.py is replaced by a stub that hands out run1, run2, ...; other python3 calls are real.
PYTHON3 = """#!/bin/bash
if [[ "$1" != *create_run.py ]]; then exec "{python3}" "$@"; fi
echo "create_run ${{*:2}}" >> "{calls}"
n=$(grep -c ^create_run "{calls}")
mkdir -p "{mlruns}/run$n"
echo "RUN_PATH={mlruns}/run$n"
echo "run$n"
"""


@pytest.fixture
def submit(tmp_path):
    """Run submit.sh with stub launchers; return its result and every command line, in order."""
    calls = tmp_path / "calls"
    mlruns = tmp_path / "bedcosmo" / "num_tracers" / "mlruns" / "5"
    python3 = subprocess.run(["which", "python3"], capture_output=True, text=True).stdout.strip()
    stubs = {
        "python3": PYTHON3.format(python3=python3, calls=calls, mlruns=mlruns),
        "torchrun": f'#!/bin/bash\necho "torchrun $*" >> "{calls}"\nexit $TRAIN_EXIT\n',
        "python": f'#!/bin/bash\necho "python $*" >> "{calls}"\n',
        "sbatch": f'#!/bin/bash\necho "sbatch $*" >> "{calls}"\n'
        f'echo "Submitted batch job 10$(grep -c ^sbatch "{calls}")"\n'
        f'echo "$BED_TRAIN_LOG" >> "{tmp_path}/train_logs"\n',
    }
    (tmp_path / "bin").mkdir()
    for name, text in stubs.items():
        (tmp_path / "bin" / name).write_text(text)
        (tmp_path / "bin" / name).chmod(0o755)

    def run(*args, train_exit=0):
        env = {
            **os.environ,
            "SCRATCH": str(tmp_path),
            "CONDA_DEFAULT_ENV": "bedcosmo",
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "TRAIN_EXIT": str(train_exit),
        }
        cmd = [str(REPO / "submit.sh"), *args]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        lines = calls.read_text().splitlines() if calls.exists() else []
        jobs_log = tmp_path / "bedcosmo" / "num_tracers" / "jobs.log"
        return SimpleNamespace(
            code=result.returncode,
            out=result.stdout + result.stderr,
            calls=[line.split() for line in lines],
            jobs_log=jobs_log.read_text() if jobs_log.exists() else "",
            train_logs=tmp_path / "train_logs",
        )

    return run


def _value(argv, flag):
    """The value argparse would take: the last one given."""
    return argv[len(argv) - argv[::-1].index(flag)]


VNMC = ("vnmc", "num_tracers", "base")
ESTIMATE_FLAGS = (
    "--n-inner",
    "64",
    "--n-outer",
    "500",
    "--exclude-nominal",
    "--proposal-step",
    "9",
)


def test_vnmc_trains_then_estimates_with_that_flow(submit):
    """One command line: the estimate gets training's flags too, training none of the estimate's."""
    r = submit(*VNMC, "--local", "--total-steps", "70", *ESTIMATE_FLAGS)
    assert r.code == 0, r.out
    assert [c[0] for c in r.calls] == ["create_run", "create_run", "torchrun", "python"]
    _, _, train, estimate = r.calls
    assert "bedcosmo.train" in train and "bedcosmo.nmc" in estimate
    assert _value(train, "--attach-run-id") == "run1"
    assert _value(estimate, "--attach-run-id") == "run2"
    assert _value(estimate, "--proposal-run") == "run1"
    assert _value(train, "--total-steps") == _value(estimate, "--total-steps") == "70"
    assert not {"--n-inner", "--n-outer", "--exclude-nominal", "--proposal-step"} & set(train)
    assert _value(estimate, "--n-inner") == "64" and _value(estimate, "--n-outer") == "500"
    assert _value(estimate, "--proposal-step") == "9" and "--exclude-nominal" in estimate
    assert "COMPLETED train base run=run1" in r.jobs_log
    assert "COMPLETED vnmc base run=run2" in r.jobs_log


def test_vnmc_stops_when_the_training_fails(submit):
    r = submit(*VNMC, "--local", train_exit=3)
    assert r.code == 3
    assert [c[0] for c in r.calls] == ["create_run", "create_run", "torchrun"]


def test_vnmc_with_a_trained_run_skips_the_training(submit):
    r = submit(*VNMC, "--local", "--proposal-run", "abc123", *ESTIMATE_FLAGS)
    assert r.code == 0, r.out
    assert [c[0] for c in r.calls] == ["create_run", "python"]
    estimate = r.calls[-1]
    assert _value(estimate, "--proposal-run") == "abc123"
    assert _value(estimate, "--n-inner") == "64" and "--exclude-nominal" in estimate
    assert "COMPLETED vnmc base run=run1" in r.jobs_log


@pytest.mark.parametrize(
    "flags, train_log", [((), "train_101.log"), (("--debug",), "debug_101.log")]
)
def test_vnmc_estimate_waits_for_the_training_on_slurm(submit, flags, train_log):
    times = ("--time", "04:00", "--eval-time", "01:00")
    r = submit(*VNMC, "--slurm", *times, "--n-inner", "64", *flags)
    assert r.code == 0, r.out
    train, estimate = (c for c in r.calls if c[0] == "sbatch")
    assert "--time=04:00:00" in train and "--time=01:00:00" in estimate
    assert "--dependency=afterany:101" in estimate and "--job-name=vnmc" in estimate
    assert any(a.endswith("train.sh") for a in train)
    assert any(a.endswith("nmc.sh") for a in estimate)
    assert _value(estimate, "--proposal-run") == _value(train, "--attach-run-id") == "run1"
    assert _value(estimate, "--mlflow-exp") == _value(train, "--mlflow-exp")
    tag = " [debug]" if flags else ""
    assert f"QUEUED    vnmc{tag} base run=run2 job=102" in r.jobs_log
    # nmc.sh reads the training's log to see whether it completed.
    [path] = r.train_logs.read_text().split()
    assert path.endswith(train_log) and path in r.jobs_log


@pytest.mark.parametrize("log, skipped", [("Run 5/run1 completed.\n", False), ("boom\n", True)])
def test_nmc_job_runs_only_after_a_completed_training(tmp_path, log, skipped):
    """The head of scripts/slurm/nmc.sh: past the check, it gets as far as loading conda."""
    train_log = tmp_path / "train.log"
    train_log.write_text(log)
    stubs = "module() { echo LOADED; exit 0; }\n"
    script = stubs + (REPO / "scripts" / "slurm" / "nmc.sh").read_text()
    env = {
        **os.environ,
        "BED_PROJECT_ROOT": str(REPO),
        "BED_JOB_LOG_DIR": str(tmp_path),
        "BED_JOBS_LOG": str(tmp_path / "jobs.log"),
        "BED_JOB_SUMMARY": "vnmc base run=run2",
        "BED_TRAIN_LOG": str(train_log),
        "SLURM_JOB_ID": "102",
        "SLURM_JOB_NAME": "vnmc",
    }
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0
    assert ("LOADED" in result.stdout) != skipped
    assert ("SKIPPED" in (tmp_path / "jobs.log").read_text()) == skipped


@pytest.mark.parametrize(
    "args, message",
    [
        ((*VNMC, "--optimize-design"), "takes no --optimize-design or --budget"),
        ((*VNMC, "--budget", "1e6"), "takes no --optimize-design or --budget"),
        (("nmc", "num_tracers", "base", "--proposal-run", "abc123"), "submit.sh vnmc num_tracers"),
    ],
)
def test_vnmc_refuses_what_it_cannot_do_before_any_job(submit, args, message):
    r = submit(*args, "--local")
    assert r.code == 1 and message in r.out
    assert r.calls == []
