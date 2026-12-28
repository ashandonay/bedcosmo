"""``--eval-*`` flags of submit.sh: what evaluate.py receives from an eval job and from auto-eval."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
RUN_ID = "abc123"


@pytest.fixture
def submit(tmp_path):
    """Run submit.sh locally with a stub torchrun; return the last command line it launched."""
    (tmp_path / "bedcosmo" / "num_tracers" / "mlruns" / "5" / RUN_ID / "metrics").mkdir(
        parents=True
    )
    calls = tmp_path / "torchrun_calls"
    stub = tmp_path / "bin" / "torchrun"
    stub.parent.mkdir()
    stub.write_text(f'#!/bin/bash\necho "$*" >> "{calls}"\n')
    stub.chmod(0o755)
    env = {
        **os.environ,
        "SCRATCH": str(tmp_path),
        "CONDA_DEFAULT_ENV": "bedcosmo",
        "PATH": f"{stub.parent}:{os.environ['PATH']}",
    }

    def run(*args):
        cmd = [str(REPO / "submit.sh"), *args, "--cosmo-model", "base", "--local"]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        return calls.read_text().splitlines()[-1].split()

    return run


@pytest.mark.parametrize(
    "job", [("eval", "num_tracers", RUN_ID), ("resume", "num_tracers", RUN_ID, "100")]
)
def test_eval_flags_reach_evaluate(submit, job):
    """In both, they replace eval_args.yaml's values, and --eval-step keeps its name."""
    argv = submit(*job, "--eval-step", "50", "--eval-n-evals", "3")
    assert "bedcosmo.evaluate" in argv
    assert argv.count("--eval-step") == 1
    assert argv[argv.index("--eval-step") + 1] == "50"
    assert argv.count("--n-evals") == 1
    assert argv[argv.index("--n-evals") + 1] == "3"
