"""Unit tests for evaluation/plotting.py: each plot is written, as a readable image.

Usage:
    pytest adhoc_teamwork/tests/unit/evaluation/test_plotting.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from adhoc_teamwork.evaluation import plotting

WEIGHTS = np.full((10, 2), 0.5)
PLOTS = {
    "method_comparison": lambda path: plotting.plot_method_comparison({"a": [1.0, 2.0], "b": [3.0]}, path),
    "crossplay_matrix": lambda path: plotting.plot_crossplay_matrix(["a", "b"], np.eye(2), path),
    "weight_trajectory": lambda path: plotting.plot_weight_trajectory(WEIGHTS, ["a", "b"], path),
    "family_comparison": lambda path: plotting.plot_family_comparison(
        {"a": {"mean": 1.0, "std_across_seeds": 0.1}}, path
    ),
    "weight_trace_grid": lambda path: plotting.plot_weight_trace_grid(
        {f"p{i}": WEIGHTS for i in range(6)}, ["a", "b"], path
    ),
}


@pytest.mark.parametrize("name", PLOTS)
def test_the_plot_is_written_into_a_new_directory(tmp_path, name):
    path = tmp_path / "new" / f"{name}.png"
    PLOTS[name](str(path))
    image = plt.imread(str(path))
    assert image.ndim == 3 and image.std() > 0, "not blank"


@pytest.mark.parametrize("name", PLOTS)
def test_no_figure_is_left_open(tmp_path, name):
    before = plt.get_fignums()
    PLOTS[name](str(tmp_path / "plot.png"))
    assert plt.get_fignums() == before
