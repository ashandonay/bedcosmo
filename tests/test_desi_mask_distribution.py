"""Empirical masks must retain joint probabilities, including exact zeros."""

import numpy as np
import pytest

from bedcosmo.num_visits.empirical.desi.plot_mask_distribution import (
    mask_statistics,
    plot_distribution,
)


def test_joint_masks_and_coactivation():
    rows = np.array([[1, 0, 0], [0.2, 0.8, 0], [0.4, 0.6, 0], [0, 0, 1]])
    stats = mask_statistics(rows)
    np.testing.assert_array_equal(stats["masks"][0], [True, True, False])
    np.testing.assert_allclose(stats["probabilities"], [0.5, 0.25, 0.25])
    np.testing.assert_array_equal(stats["active_counts"], [2, 2, 0])
    np.testing.assert_allclose(stats["coactivation"], [[0.75, 0.5, 0], [0.5, 0.5, 0], [0, 0, 0.25]])


@pytest.mark.parametrize("rows", [[], [[0, 0]], [[-1, 2]], [[np.nan, 1]]])
def test_invalid_rows(rows):
    with pytest.raises(ValueError, match="fraction rows"):
        mask_statistics(rows)


def test_plot_and_export_complete_population(tmp_path):
    rows = np.array([[1, 0, 2, 0.1], [0.5, 0.5, 3, 0.2], [0.4, 0.6, 4, 0.3]])
    path = tmp_path / "fit.npz"
    np.savez(path, training_rows=rows)
    out = tmp_path / "plots"
    plot_distribution(path, out, top=1)
    for name in ["mask_distribution.png", "mask_distribution.pdf", "all_masks.png"]:
        assert (out / name).stat().st_size > 0
    table = np.genfromtxt(out / "mask_probabilities.csv", delimiter=",", names=True)
    assert table["galaxies"].sum() == 3
    assert table["probability"].sum() == pytest.approx(1)
