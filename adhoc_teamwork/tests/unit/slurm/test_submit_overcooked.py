"""Unit tests for slurm/submit_overcooked.sh: which jobs it submits, read from a fake
``sbatch`` that only prints its arguments.

Usage:
    pytest adhoc_teamwork/tests/unit/slurm/test_submit_overcooked.py
"""

import os
import subprocess

import pytest

import adhoc_teamwork

REPO = os.path.dirname(os.path.dirname(os.path.abspath(adhoc_teamwork.__file__)))


@pytest.fixture
def submit(tmp_path):
    """Runs the script; returns one string per submitted job."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("sbatch", 'echo "sbatch $@"'), ("squeue", "true")):
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("WANDB")}

    def _submit(**settings):
        defaults = dict(LAYOUTS="unident_s", POPULATION="hsp-w1", SEEDS="0", ONLY="train", ADHOC_SCRATCH=str(tmp_path))
        env = {**inherited, **defaults, **settings, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
        result = subprocess.run(
            ["bash", "adhoc_teamwork/slurm/submit_overcooked.sh"], cwd=REPO, env=env, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
        return [line for line in result.stdout.splitlines() if line.startswith("sbatch ")]

    return _submit


def test_one_job_per_layout_arm_and_seed(submit):
    jobs = submit(LAYOUTS="unident_s random3", ARMS="actor_critic:sp reinforce:sp", SEEDS="0 1 2")
    assert len(jobs) == 2 * 2 * 3


def test_a_job_trains_and_then_evaluates_the_same_run(submit):
    (job,) = submit(ARMS="actor_critic:sp+biased")
    train, evaluate = job.split(":::")
    assert "chain.sh" in train and "train_adaptive_ensemble" in train
    assert "--train-partners sp+biased --advantage actor_critic" in train
    out = train.split("--out ")[1].strip()
    assert out.endswith("/runs/unident_s/hsp-w1/actor_critic-sp+biased/seed0")
    assert f"--ensemble {out}/ensemble.pt" in evaluate and f"--out {out}/eval" in evaluate


@pytest.mark.parametrize(
    "arm, folder, expected",
    [
        (
            "actor_critic:sp:memoryless",
            "actor_critic-sp-memoryless",
            "--encoder-ablation memoryless --action-rule sample",
        ),
        ("actor_critic:sp:static", "actor_critic-sp-static", "--encoder-ablation static --action-rule sample"),
        (
            "actor_critic:no-mep:none:argmax",
            "actor_critic-no-mep-argmax",
            "--encoder-ablation none --action-rule argmax",
        ),
        ("actor_critic:sp:none:anneal", "actor_critic-sp-anneal", "--temperature-start 1.0 --temperature-end 0.3"),
        (
            "actor_critic:sp:none:anneal@0.5",
            "actor_critic-sp-anneal0.5",
            "--temperature-start 1.0 --temperature-end 0.5",
        ),
        (
            "actor_critic:sp:none:anneal@0.5-0.5",
            "actor_critic-sp-anneal0.5-0.5",
            "--temperature-start 0.5 --temperature-end 0.5",
        ),
    ],
)
def test_arms_are_named_after_what_differs(submit, arm, folder, expected):
    (job,) = submit(ARMS=arm)
    assert f"/{folder}/seed0" in job and expected in job


def test_a_continued_arm_starts_from_the_run_trained_by_sampling(submit):
    (job,) = submit(ARMS="actor_critic:sp:none:anneal@0.5:ft")
    assert "/actor_critic-sp-anneal0.5-ft/seed0" in job
    assert "/actor_critic-sp/seed0/train_state.pt" in job.split("--init-from ")[1].split()[0]


@pytest.mark.parametrize(
    "arm, folder, rule", [("cmaes:sp", "cmaes-sp", "sample"), ("cmaes:sp:none:argmax", "cmaes-sp-argmax", "argmax")]
)
def test_evolved_weights_use_their_own_trainer_and_evaluation(submit, arm, folder, rule):
    (job,) = submit(ARMS=arm)
    train, evaluate = job.split(":::")
    assert "evolve_static_weights" in train and f"--action-rule {rule}" in train
    assert "--what static" in evaluate and f"/{folder}/seed0/weights.json" in evaluate


def test_only_the_chosen_kinds_of_job_are_submitted(submit):
    assert len(submit(ONLY="baselines")) == 2, "sampled and argmax"
    assert "build_crossplay_matrix" in submit(ONLY="crossplay")[0]
    assert "--what population" in submit(ONLY="population")[0]


def test_dependencies_are_passed_to_training_jobs(submit):
    (job,) = submit(ARMS="actor_critic:sp", TRAIN_DEPENDENCY="afterok:5")
    assert "--dependency=afterok:5 --kill-on-invalid-dep=yes" in job


def test_only_finished_runs_are_reevaluated(submit, tmp_path):
    run = tmp_path / "runs" / "unident_s" / "hsp-w1" / "actor_critic-sp" / "seed0"
    run.mkdir(parents=True)
    (run / "ensemble.pt").write_text("")
    jobs = submit(ONLY="reeval", ARMS="actor_critic:sp", SEEDS="0 1")
    assert len(jobs) == 1 and "--what ensemble" in jobs[0] and "train_adaptive_ensemble" not in jobs[0]


def test_personal_wandb_settings_start_a_sync(submit, tmp_path):
    (tmp_path / "local.env").write_text("export WANDB_PROJECT=p\n")
    assert "sync_wandb" in submit(ONLY="crossplay")[-1]
