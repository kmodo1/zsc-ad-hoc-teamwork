"""Unit tests for slurm/env.sh: the environment that cluster jobs run in.

Usage:
    pytest adhoc_teamwork/tests/unit/slurm/test_env.py
"""

import os
import subprocess

import pytest

import adhoc_teamwork

REPO = os.path.dirname(os.path.dirname(os.path.abspath(adhoc_teamwork.__file__)))


@pytest.fixture
def source(tmp_path):
    """Sources env.sh and returns the value of one variable (or fails)."""

    def _source(variable, check=True, **settings):
        env = {
            "PATH": os.environ["PATH"],
            "HOME": "/home/me",
            "USER": "me",
            "ADHOC_REPO": REPO,
            "ADHOC_SCRATCH": str(tmp_path),
            **settings,
        }
        command = f'source "{REPO}/adhoc_teamwork/slurm/env.sh" && echo "${variable}"'
        result = subprocess.run(["bash", "-c", command], env=env, capture_output=True, text=True, cwd=str(tmp_path))
        if check:
            assert result.returncode == 0, result.stderr
        return result.stdout.strip() if check else result

    return _source


def test_the_vendored_zsceval_comes_first(source):
    assert source("PYTHONPATH", PYTHONPATH="/other").split(":") == [REPO, f"{REPO}/ZSC-Eval", "/other"]


def test_jobs_run_in_the_repository(source):
    assert source("PWD") == REPO


def test_outputs_go_to_scratch(source, tmp_path):
    assert source("ZSC_RESULTS_DIR") == f"{tmp_path}/zsc_results"


def test_personal_settings_are_read_from_outside_the_repository(source, tmp_path):
    (tmp_path / "local.env").write_text("export ZSC_POLICY_POOL=/my/pool\n")
    assert source("POLICY_POOL") == "/my/pool"


def test_inference_does_not_oversubscribe_the_cpus(source):
    assert source("OMP_NUM_THREADS") == "1"


def test_another_folder_is_refused(source):
    result = source("PWD", check=False, ADHOC_REPO="/tmp")
    assert "not the repository root" in result.stderr and result.stdout == ""
