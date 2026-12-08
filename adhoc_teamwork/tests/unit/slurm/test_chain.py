"""Unit tests for slurm/chain.sh.

Usage:
    pytest adhoc_teamwork/tests/unit/slurm/test_chain.py
"""

import os
import subprocess

import adhoc_teamwork

CHAIN = os.path.join(os.path.dirname(adhoc_teamwork.__file__), "slurm", "chain.sh")


def _run(*args):
    return subprocess.run(["bash", CHAIN, *args], capture_output=True, text=True)


def test_one_command_runs():
    assert _run("echo", "one").stdout == "one\n"


def test_commands_run_in_order():
    assert _run("echo", "one", ":::", "echo", "two").stdout == "one\ntwo\n"


def test_a_failure_stops_the_chain_and_is_reported():
    result = _run("false", ":::", "echo", "two")
    assert result.returncode != 0 and result.stdout == ""


def test_arguments_with_spaces_stay_together():
    assert _run("printf", "%s|", "a b", "c").stdout == "a b|c|"
