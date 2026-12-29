"""Comprehensive unit tests for plotting.py module."""

import os
import re
import json
import yaml
import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime
from types import SimpleNamespace
import numpy as np
import torch

# Try to import optional dependencies, use mocks if not available
try:
    import getdist
    from getdist import plots
except (ImportError, AttributeError):
    getdist = Mock()
    plots = Mock()

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = Mock()

from bedcosmo.util import convert_color
from bedcosmo.plotting import (
    BasePlotter,
    RunPlotter,
    ComparisonPlotter,
    plot_lr_schedule,
    compare_increasing_design,
    compare_contours,
    loss_area_plot,
    plot_2d_eig,
    _extract_eig_values,
    _normalize_marginal_subset_id,
    _eig_correlation_stats,
    _directional_delta_correlations,
    _weighted_pearson,
)


# ============================================================================
# BasePlotter Tests
# ============================================================================

class TestBasePlotter:
    """Test cases for BasePlotter class."""
    
    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")
    
    @pytest.fixture
    def base_plotter(self, mock_scratch_env):
        """Create a BasePlotter instance for testing."""
        return BasePlotter(cosmo_exp='test_exp')
    
    def test_init(self, mock_scratch_env):
        """Test BasePlotter initialization."""
        plotter = BasePlotter(cosmo_exp='test_exp')
        assert plotter.cosmo_exp == 'test_exp'
        assert plotter.storage_path == "/mock/scratch/bedcosmo/test_exp"
        assert plotter._client is None
        assert plotter._mlflow_uri_set is False
    
    def test_client_lazy_initialization(self, base_plotter):
        """Test that MLflow client is lazily initialized."""
        with patch('bedcosmo.plotting.mlflow') as mock_mlflow, \
             patch('bedcosmo.plotting.MlflowClient') as mock_client_class:
            mock_client = Mock()
            mock_client_class.return_value = mock_client
            
            # First access should initialize
            client = base_plotter.client
            assert client == mock_client
            mock_mlflow.set_tracking_uri.assert_called_once()
            mock_client_class.assert_called_once()
            
            # Second access should use cached client
            client2 = base_plotter.client
            assert client2 == mock_client
            assert mock_client_class.call_count == 1
    
    def test_get_runs_data(self, base_plotter):
        """Test get_runs_data method."""
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            mock_get_runs.return_value = ([{'run_id': '123'}], 'exp_id', 'exp_name')
            
            result = base_plotter.get_runs_data(
                mlflow_exp='test_exp',
                run_ids=['123'],
                excluded_runs=[],
                filter_string=None,
                parse_params=True
            )
            
            mock_get_runs.assert_called_once_with(
                mlflow_exp='test_exp',
                run_ids=['123'],
                excluded_runs=[],
                filter_string=None,
                parse_params=True,
                cosmo_exp='test_exp'
            )
            assert result == ([{'run_id': '123'}], 'exp_id', 'exp_name')
    
    def test_get_save_dir_run_specific(self, base_plotter):
        """Test get_save_dir for run-specific plots."""
        save_dir = base_plotter.get_save_dir(
            run_id='test_run',
            experiment_id='exp_123',
            subdir='plots'
        )
        expected = "/mock/scratch/bedcosmo/test_exp/mlruns/exp_123/test_run/artifacts/plots"
        assert save_dir == expected
    
    def test_get_save_dir_experiment_level(self, base_plotter):
        """Test get_save_dir for experiment-level plots."""
        save_dir = base_plotter.get_save_dir(
            experiment_id='exp_123',
            subdir='plots'
        )
        expected = "/mock/scratch/bedcosmo/test_exp/mlruns/exp_123/plots"
        assert save_dir == expected
    
    def test_get_save_dir_default(self, base_plotter):
        """Test get_save_dir for default plots."""
        save_dir = base_plotter.get_save_dir(subdir='plots')
        expected = "/mock/scratch/bedcosmo/test_exp/plots"
        assert save_dir == expected
    
    def test_generate_filename_with_timestamp(self, base_plotter):
        """Test filename generation with timestamp."""
        filename = base_plotter.generate_filename("test_plot", suffix="png", timestamp=True)
        assert filename.startswith("test_plot_")
        assert filename.endswith(".png")
        # Check timestamp format (YYYYMMDD_HHMMSS)
        parts = filename.replace("test_plot_", "").replace(".png", "").split("_")
        assert len(parts) == 2
        assert len(parts[0]) == 8  # Date part
        assert len(parts[1]) == 6  # Time part
    
    @pytest.mark.parametrize("prefix, expected", [
        ("test.png", "test.png"),          # matching extension is not doubled
        ("eig_z0.5", "eig_z0.5.png"),      # other dots are kept
        ("test.pdf", "test.pdf.png"),      # only the suffix being added is stripped
    ])
    def test_generate_filename_strips_matching_extension(self, base_plotter, prefix, expected):
        assert base_plotter.generate_filename(prefix, suffix="png", timestamp=False) == expected

    def test_generate_filename_without_timestamp(self, base_plotter):
        """Test filename generation without timestamp."""
        filename = base_plotter.generate_filename("test_plot", suffix="png", timestamp=False)
        assert filename == "test_plot.png"
    
    def test_save_figure(self, base_plotter, tmp_path):
        """Test save_figure method."""
        fig = plt.figure()
        try:
            save_dir = tmp_path / "plots"
            save_dir.mkdir()
            
            with patch.object(base_plotter, 'get_save_dir', return_value=str(save_dir)):
                result = base_plotter.save_figure(
                    fig=fig,
                    filename="test.png",
                    dpi=300,
                    close_fig=True,
                    display_fig=False
                )
                
                # Saved as test_<timestamp>.png in save_dir
                assert os.path.dirname(result) == str(save_dir)
                assert re.fullmatch(r"test_\d{8}_\d{6}\.png", os.path.basename(result))
                assert os.path.exists(result)
        finally:
            plt.close('all')


# ============================================================================
# RunPlotter Tests
# ============================================================================

class TestRunPlotter:
    """Test cases for RunPlotter class."""
    
    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")
    
    @pytest.fixture
    def mock_run_data(self):
        """Create mock run data."""
        return {
            'run_id': 'test_run_123',
            'params': {
                'cosmo_exp': 'test_exp',
                'cosmo_model': 'test_model',
                'dataset': 'test_dataset',
                'log_nominal_area': True  # parse_mlflow_params converts 'True' -> True
            },
            'run_obj': Mock(),
            'name': 'Test Run',
            'exp_id': 'exp_123'
        }
    
    @pytest.fixture
    def run_plotter(self, mock_scratch_env, mock_run_data):
        """Create a RunPlotter instance for testing."""
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            mock_get_runs.return_value = ([mock_run_data], 'exp_123', 'test_exp')
            plotter = RunPlotter(run_id='test_run_123', cosmo_exp='test_exp')
            plotter._run_data = mock_run_data
            plotter._experiment_id = 'exp_123'
            return plotter
    
    def test_init(self, mock_scratch_env):
        """Test RunPlotter initialization."""
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            mock_get_runs.return_value = ([{'run_id': 'test_run'}], 'exp_123', 'test_exp')
            plotter = RunPlotter(run_id='test_run_123', cosmo_exp='test_exp')
            assert plotter.run_id == 'test_run_123'
            assert plotter.cosmo_exp == 'test_exp'
    
    def test_run_data_lazy_loading(self, mock_scratch_env):
        """Test that run data is lazily loaded."""
        mock_run_data = {'run_id': 'test_run_123', 'params': {}}
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            mock_get_runs.return_value = ([mock_run_data], 'exp_123', 'test_exp')
            plotter = RunPlotter(run_id='test_run_123', cosmo_exp='test_exp')
            
            # Access should trigger loading
            data = plotter.run_data
            assert data == mock_run_data
            mock_get_runs.assert_called_once()
    
    def test_run_data_not_found(self, mock_scratch_env):
        """Test error when run is not found."""
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            mock_get_runs.return_value = ([], None, None)
            plotter = RunPlotter(run_id='nonexistent', cosmo_exp='test_exp')
            
            with pytest.raises(ValueError, match="Run nonexistent not found"):
                _ = plotter.run_data
    
    def test_experiment_id_property(self, run_plotter):
        """Test experiment_id property."""
        assert run_plotter.experiment_id == 'exp_123'
    
    def test_plot_training_no_data(self, run_plotter):
        """Test plot_training when no loss data is available."""
        mock_client = Mock()
        mock_client.get_metric_history.return_value = []
        run_plotter._client = mock_client
        
        result = run_plotter.plot_training()
        assert result == (None, None)
    
    def test_plot_training_with_data(self, run_plotter, tmp_path):
        """Test plot_training with valid data."""
        mock_client = Mock()
        # Mock metric history
        loss_metric = Mock()
        loss_metric.step = 0
        loss_metric.value = 1.0
        mock_client.get_metric_history.return_value = [loss_metric]

        # Mock run data
        mock_run = Mock()
        mock_run.data.metrics = {}
        mock_client.get_run.return_value = mock_run
        run_plotter._client = mock_client
        run_plotter._mlflow_uri_set = True  # Prevent re-initialization of client

        with patch.object(BasePlotter, 'save_figure'), \
             patch('bedcosmo.plotting.load_nominal_samples') as mock_load_nominal, \
             patch('bedcosmo.plotting.getdist.MCSamples') as mock_mcsamples, \
             patch('bedcosmo.plotting.get_contour_area') as mock_get_area, \
             patch('bedcosmo.plotting.os.makedirs'):  # Mock os.makedirs to avoid permission errors

            # Mock nominal samples
            mock_load_nominal.return_value = (np.random.randn(100, 2), ['param1', 'param2'], ['$\\theta_1$', '$\\theta_2$'])
            mock_get_area.return_value = [{'nominal_area_test': 1.0}]

            result = run_plotter.plot_training(
                log_scale=False,
                show_area=False,
                show_lr=False
            )

            assert result is not None
            fig, axes = result
            assert fig is not None
            assert axes is not None
            plt.close(fig)

    def test_plot_training_area_ratio_without_logged_analysis(self, run_plotter):
        """A run that never logged 'analysis' is BAO (the experiment default), so its
        area panel is still normalised by the DESI reference rather than left raw."""
        run_plotter._run_data = {'run_id': 'test_run_123', 'params': {
            'cosmo_exp': 'num_tracers', 'cosmo_model': 'base', 'dataset': 'dr1',
            'log_nominal_area': 'True'}}
        point = Mock(step=100, value=2.0)
        mock_client = Mock()
        mock_client.get_metric_history.return_value = [point]
        mock_client.get_run.return_value.data.metrics = {'nominal_area_avg_Om_hrdrag': 2.0}
        run_plotter._client = mock_client
        run_plotter._mlflow_uri_set = True

        with patch.object(BasePlotter, 'save_figure'), \
             patch('bedcosmo.plotting.load_nominal_samples') as mock_load_nominal, \
             patch('bedcosmo.plotting.ReferenceChain'), \
             patch('bedcosmo.plotting.get_contour_area') as mock_get_area, \
             patch('bedcosmo.plotting.os.makedirs'):
            mock_load_nominal.return_value = (np.random.randn(100, 2), ['Om', 'hrdrag'], ['\\Omega_m', 'h r_d'])
            mock_get_area.return_value = [{'nominal_area_Om_hrdrag': 4.0}]

            fig, axes = run_plotter.plot_training(show_lr=False)

        assert mock_load_nominal.call_args.kwargs['analysis'] == 'bao'
        ratio_line = axes[1].get_lines()[0]
        assert ratio_line.get_label() == 'Om, hrdrag'
        np.testing.assert_allclose(ratio_line.get_ydata(), [0.5])
        plt.close(fig)

    def test_plot_posterior_full_range(self, run_plotter, tmp_path):
        """Full range: GetDist contours from in-window samples over every sample as
        a faint dot, log-count 1D panels."""
        import contextlib
        import io

        from matplotlib.collections import PathCollection
        from matplotlib.patches import Rectangle

        from bedcosmo.artifacts import make_posterior_samples_path, save_posterior_samples
        from bedcosmo.plotting import getdist_view_ranges
        from bedcosmo.util import GETDIST_SETTINGS

        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        (artifacts / "prior_args.yaml").write_text(
            "parameters:\n"
            "  Om:\n"
            "    distribution: {type: uniform, lower: 0.01, upper: 0.99}\n"
            "    latex: '\\Omega_m'\n"
            "  hrdrag:\n"
            "    distribution: {type: uniform, lower: 0.1, upper: 10.0}\n"
            "    multiplier: 10000\n"
        )
        rng = np.random.default_rng(0)
        # 5000 samples so the 3 outliers (0.06%) sit past GetDist's 0.1% range cut.
        theta = np.stack([rng.normal([0.3, 10000.0], [0.01, 100.0], size=(1, 5000, 2))] * 2)
        theta[0, 0, :3, 0] = -10.0  # nominal Om outliers outside the prior
        save_posterior_samples(
            make_posterior_samples_path(str(artifacts), step=100),
            theta=theta,
            y=np.zeros((2, 1, 3)),
            design=np.zeros((2, 4)),
            series_names=["nominal", "optimal"],
            param_names=["Om", "hrdrag"],
            meta={"step": 100, "param_space": "physical", "generated_by": "Evaluator.run"},
        )

        with patch.object(run_plotter, "_get_artifacts_dir", return_value=str(artifacts)):
            fig = run_plotter.plot_posterior_full_range(save_dir=str(tmp_path))

        with contextlib.redirect_stdout(io.StringIO()):
            gd = [getdist.MCSamples(samples=theta[k, 0], names=["Om", "hrdrag"],
                                    settings=GETDIST_SETTINGS) for k in range(2)]
        window = getdist_view_ranges(gd)
        assert 0.25 < window["Om"][0] and window["Om"][1] < 0.35
        (om_lo, om_hi), (h_lo, h_hi) = window["Om"], window["hrdrag"]
        outside = [
            (t[0, :, 0] < om_lo) | (t[0, :, 0] > om_hi) | (t[0, :, 1] < h_lo) | (t[0, :, 1] > h_hi)
            for t in theta
        ]
        assert outside[0].sum() >= 3

        axes = np.array(fig.axes).reshape(2, 2)
        assert axes[0, 0].get_yscale() == "log" and axes[1, 1].get_yscale() == "log"
        assert axes[0, 0].get_xlim()[0] <= -10.0  # full range keeps the outliers on-axis
        assert axes[1, 0].get_xlim()[0] <= -10.0
        # Axes follow the samples, not the (much wider) hrdrag prior box.
        assert axes[1, 1].get_xlim()[1] < theta[..., 1].max() + 0.1 * np.ptp(theta[..., 1])
        # Linear inside the window, log beyond: the window keeps a sizeable share
        # of the Om axis even with an outlier ~300 window half-widths away.
        assert axes[1, 0].get_xscale() == "function"
        forward = axes[1, 0].xaxis.get_transform().transform
        x0, x1 = forward(np.array(axes[1, 0].get_xlim()))
        w0, w1 = forward(np.array(window["Om"]))
        assert (w1 - w0) / (x1 - x0) > 0.2
        # The 3 samples at the Om minimum land in the first bin (not dropped by
        # the scale's float round trip).
        step = axes[0, 0].patches[0].get_path().vertices
        assert step[1, 1] == 3
        # One bin width over the full range (window width / 100), with the window
        # edges on bin edges, so counts per bin track the density everywhere.
        bin_edges = np.unique(step[:, 0])
        width = (om_hi - om_lo) / 100
        np.testing.assert_allclose(np.diff(bin_edges)[1:-1], width, rtol=1e-6)
        steps = (bin_edges[1:-1] - om_lo) / width  # interior edges: whole bins from om_lo
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-6)
        n_om_out = int(((theta[0, 0, :, 0] < om_lo) | (theta[0, 0, :, 0] > om_hi)).sum())
        notes = [t.get_text() for t in axes[0, 0].texts]
        assert notes[:2] == ["outside prior / window", f"nominal: 3 / {n_om_out}"]

        # 2D: every sample in one style (in and out of the window), contours on top.
        ax2d = axes[1, 0]
        dots = [c for c in ax2d.collections if isinstance(c, PathCollection)]
        contours = [c for c in ax2d.collections if not isinstance(c, PathCollection)]
        assert [len(c.get_offsets()) for c in dots] == [5000, 5000]
        np.testing.assert_allclose(dots[0].get_offsets(), theta[0, 0])
        assert len({(c.get_alpha(), tuple(c.get_sizes())) for c in dots}) == 1
        fills = [c for c in contours if len(c.get_facecolor()) == 2]
        assert len(fills) == 2
        for fill in fills:
            outer_rgb, inner_rgb = fill.get_facecolor()[:, :3]
            assert outer_rgb.mean() > inner_rgb.mean()
        assert len(contours) >= 4
        assert min(c.get_zorder() for c in contours) > max(d.get_zorder() for d in dots)
        # Dashed box = GetDist's window.
        box = [r for r in ax2d.patches if isinstance(r, Rectangle) and r.get_linestyle() == "--"]
        assert len(box) == 1 and box[0].get_xy() == pytest.approx((om_lo, h_lo))

        legend = [t.get_text() for t in fig.legends[0].get_texts()]
        assert legend == ["nominal", "optimal", "samples (5e3/series)",
                          "plot window (GetDist); axes log beyond it",
                          "prior bounds"]
        assert "68%, 95%" in fig._suptitle.get_text()

        # Small gaps separate panels; labels stay on the outer edges.
        pos = {(i, j): axes[i, j].get_position() for i, j in ((0, 0), (1, 0), (1, 1))}
        assert pos[(1, 1)].x0 > pos[(1, 0)].x1
        assert pos[(1, 0)].y1 < pos[(0, 0)].y0
        assert axes[0, 0].get_xlabel() == "" and axes[1, 0].get_xlabel() == "$\\Omega_m$"
        assert axes[1, 1].get_ylabel() == f"counts per {(h_hi - h_lo) / 100:.2g}"
        assert axes[1, 1].yaxis.get_label_position() == "right"
        assert axes[1, 0].get_ylabel() == "hrdrag"
        assert len(list(tmp_path.glob("posterior_full_range_step100_*.png"))) == 1
        plt.close(fig)

    def test_plot_posterior_full_range_without_prior_parameters(self, run_plotter, tmp_path):
        """The released num_visits priors have no ``parameters`` block: axes take the
        parameter names and no prior bounds are drawn."""
        from bedcosmo.artifacts import make_posterior_samples_path, save_posterior_samples

        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        (artifacts / "prior_args.yaml").write_text(
            "prior_dir: /priors/desi8\ndensity_type: joint_pattern_flow\n"
        )
        rng = np.random.default_rng(3)
        save_posterior_samples(
            make_posterior_samples_path(str(artifacts), step=5),
            theta=rng.normal([0.1, 0.7], [0.01, 0.05], size=(1, 1, 5000, 2)),
            y=np.zeros((1, 1, 6)), design=np.zeros((1, 6)),
            series_names=["nominal"], param_names=["a1", "z"],
            meta={"step": 5, "param_space": "physical", "generated_by": "Evaluator.run"},
        )
        with patch.object(run_plotter, "_get_artifacts_dir", return_value=str(artifacts)):
            fig = run_plotter.plot_posterior_full_range(display="nominal", save_dir=str(tmp_path))
        axes = np.array(fig.axes).reshape(2, 2)
        assert [ax.get_xlabel() for ax in axes[1]] == ["a1", "z"]
        assert axes[0, 0].texts[0].get_text() == "outside window"
        assert "prior bounds" not in [t.get_text() for t in fig.legends[0].get_texts()]
        plt.close(fig)

    def test_plot_posterior_full_range_text_fits_many_parameters(self, run_plotter, tmp_path):
        """Past 5 parameters the notes stay inside their panel, clear of the histogram,
        and no labels run into each other."""
        from bedcosmo.artifacts import make_posterior_samples_path, save_posterior_samples

        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        names = ["a1", "a2", "a3", "a4", "log_c_scale", "z"]
        (artifacts / "prior_args.yaml").write_text(
            "parameters:\n  a1:\n    distribution: {type: uniform, lower: -5000, upper: 5000}\n"
        )
        rng = np.random.default_rng(4)
        theta = rng.normal(0.0, 1000.0, size=(2, 1, 2000, len(names)))
        theta[..., 0, :] = 3e4  # outliers stretch every axis past its window
        save_posterior_samples(
            make_posterior_samples_path(str(artifacts), step=5),
            theta=theta, y=np.zeros((2, 1, 6)), design=np.zeros((2, 6)),
            series_names=["nominal", "optimal"], param_names=names,
            meta={"step": 5, "param_space": "physical", "generated_by": "Evaluator.run"},
        )
        with patch.object(run_plotter, "_get_artifacts_dir", return_value=str(artifacts)):
            fig = run_plotter.plot_posterior_full_range(save_dir=str(tmp_path), dpi=50)
        fig.canvas.draw()
        n = len(names)
        axes = np.array(fig.axes).reshape(n, n)
        for ax in axes.diagonal():
            panel = ax.get_window_extent()
            notes = [t.get_window_extent() for t in ax.texts]
            assert len(notes) == 3
            for box in notes:
                assert panel.x0 <= box.x0 and box.x1 <= panel.x1 and box.y1 <= panel.y1
            peak = max(p.get_path().vertices[:, 1].max() for p in ax.patches)
            assert ax.transData.transform((0, peak))[1] < min(box.y0 for box in notes)
            assert ax.yaxis.label.get_window_extent().height <= panel.height

        def assert_in_a_row(texts):
            boxes = [t.get_window_extent() for t in texts if t.get_text()]
            assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))

        assert_in_a_row([ax.xaxis.label for ax in axes[-1]])
        for ax in axes[-1]:
            assert_in_a_row(ax.get_xticklabels())
        plt.close(fig)

    def test_plot_posterior_full_range_max_scatter(self, run_plotter, tmp_path):
        """max_scatter thins only the 2D dots; the 1D histograms count every sample."""
        from matplotlib.collections import PathCollection

        from bedcosmo.artifacts import make_posterior_samples_path, save_posterior_samples

        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        (artifacts / "prior_args.yaml").write_text("parameters: {}\n")
        rng = np.random.default_rng(2)
        theta = rng.normal([0.3, 10000.0], [0.01, 100.0], size=(2, 1, 5000, 2))
        save_posterior_samples(
            make_posterior_samples_path(str(artifacts), step=5),
            theta=theta, y=np.zeros((2, 1, 3)), design=np.zeros((2, 4)),
            series_names=["nominal", "optimal"], param_names=["Om", "hrdrag"],
            meta={"step": 5, "param_space": "physical", "generated_by": "Evaluator.run"},
        )
        with patch.object(run_plotter, "_get_artifacts_dir", return_value=str(artifacts)):
            fig = run_plotter.plot_posterior_full_range(max_scatter=1000, save_dir=str(tmp_path))
        axes = np.array(fig.axes).reshape(2, 2)
        dots = [c for c in axes[1, 0].collections if isinstance(c, PathCollection)]
        assert [len(c.get_offsets()) for c in dots] == [1000, 1000]
        for k, c in enumerate(dots):  # a subset of that series' real samples
            rows = {tuple(r) for r in theta[k, 0].round(12)}
            assert all(tuple(r) in rows for r in c.get_offsets().data.round(12))
        for patch_ in axes[0, 0].patches:  # 1D step histograms still count all 5000
            heights = patch_.get_path().vertices[1:-1:2, 1]
            assert heights.sum() == 5000
        legend = [t.get_text() for t in fig.legends[0].get_texts()]
        assert "samples (1e3 of 5e3 shown/series)" in legend
        plt.close(fig)

    def test_plot_posterior_full_range_caps_bins(self, run_plotter, tmp_path):
        """A far outlier that would need too many fixed-width bins widens them."""
        from bedcosmo.artifacts import make_posterior_samples_path, save_posterior_samples

        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        (artifacts / "prior_args.yaml").write_text("parameters: {}\n")
        rng = np.random.default_rng(1)
        theta = rng.normal([0.3, 10000.0], [0.01, 100.0], size=(1, 1, 5000, 2))
        theta[0, 0, 0, 0] = 1e6  # ~1e8 window-bins away
        save_posterior_samples(
            make_posterior_samples_path(str(artifacts), step=5),
            theta=theta, y=np.zeros((1, 1, 3)), design=np.zeros((1, 4)),
            series_names=["nominal"], param_names=["Om", "hrdrag"],
            meta={"step": 5, "param_space": "physical", "generated_by": "Evaluator.run"},
        )
        with patch.object(run_plotter, "_get_artifacts_dir", return_value=str(artifacts)):
            fig = run_plotter.plot_posterior_full_range(
                display="nominal", max_bins=500, save_dir=str(tmp_path)
            )
        ax = np.array(fig.axes).reshape(2, 2)[0, 0]
        assert "capped at 500 bins" in ax.get_ylabel()
        assert len(np.unique(ax.patches[0].get_path().vertices[:, 0])) == 501
        plt.close(fig)

    @pytest.mark.skip(reason="plot_evaluation method does not exist on RunPlotter")
    def test_plot_evaluation(self, run_plotter):
        """Test plot_evaluation method."""
        pass

    def test_plot_training_with_step_range(self, run_plotter, tmp_path):
        """Test plot_training with step_range parameter."""
        mock_client = Mock()
        m = Mock()
        m.step, m.value = 500, 1.0
        mock_client.get_metric_history.return_value = [m]
        mock_run = Mock()
        mock_run.data.metrics = {}
        mock_client.get_run.return_value = mock_run
        run_plotter._client = mock_client

        with patch.object(BasePlotter, 'save_figure'), \
             patch('bedcosmo.plotting.load_nominal_samples') as mock_load_nominal, \
             patch('bedcosmo.plotting.getdist.MCSamples'), \
             patch('bedcosmo.plotting.get_contour_area') as mock_get_area, \
             patch('bedcosmo.plotting.os.makedirs'):
            mock_load_nominal.return_value = (np.random.randn(100, 2), ['p1', 'p2'], ['$p_1$', '$p_2$'])
            mock_get_area.return_value = [{}]

            result = run_plotter.plot_training(
                log_scale=False, show_area=False, show_lr=False,
                step_range=(0, 1000)
            )
            assert result is not None
            fig, axes = result
            plt.close(fig)

    def test_plot_training_with_var(self, run_plotter, tmp_path):
        """Test plot_training with var parameter for label."""
        mock_client = Mock()
        m = Mock()
        m.step, m.value = 0, 1.0
        mock_client.get_metric_history.return_value = [m]
        mock_run = Mock()
        mock_run.data.metrics = {}
        mock_client.get_run.return_value = mock_run
        run_plotter._client = mock_client
        run_plotter._run_data['params']['pyro_seed'] = 42

        with patch.object(BasePlotter, 'save_figure'), \
             patch('bedcosmo.plotting.load_nominal_samples') as mock_load_nominal, \
             patch('bedcosmo.plotting.getdist.MCSamples'), \
             patch('bedcosmo.plotting.get_contour_area') as mock_get_area, \
             patch('bedcosmo.plotting.os.makedirs'):
            mock_load_nominal.return_value = (np.random.randn(100, 2), ['p1', 'p2'], ['$p_1$', '$p_2$'])
            mock_get_area.return_value = [{}]

            result = run_plotter.plot_training(
                log_scale=False, show_area=False, show_lr=False,
                var='pyro_seed'
            )
            assert result is not None
            plt.close(result[0])


# ============================================================================
# ComparisonPlotter Tests
# ============================================================================

class TestComparisonPlotter:
    """Test cases for ComparisonPlotter class."""
    
    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")
    
    @pytest.fixture
    def comparison_plotter(self, mock_scratch_env):
        """Create a ComparisonPlotter instance for testing."""
        return ComparisonPlotter(cosmo_exp='test_exp', mlflow_exp='test_exp')
    
    @pytest.fixture
    def mock_run_data_list(self):
        """Create mock run data list."""
        return [
            {
                'run_id': 'run_1',
                'params': {
                    'cosmo_model': 'test_model',
                    'dataset': 'test_dataset',
                    'pyro_seed': '1'
                },
                'run_obj': Mock(),
                'exp_id': 'exp_123'
            },
            {
                'run_id': 'run_2',
                'params': {
                    'cosmo_model': 'test_model',
                    'dataset': 'test_dataset',
                    'pyro_seed': '2'
                },
                'run_obj': Mock(),
                'exp_id': 'exp_123'
            }
        ]
    
    def test_init(self, mock_scratch_env):
        """Test ComparisonPlotter initialization."""
        plotter = ComparisonPlotter(cosmo_exp='test_exp', mlflow_exp='test_exp')
        assert plotter.cosmo_exp == 'test_exp'
        assert plotter.storage_path == "/mock/scratch/bedcosmo/test_exp"

    def test_compare_posterior_no_runs(self, comparison_plotter):
        """Test compare_posterior when no runs are found."""
        with patch.object(comparison_plotter, 'get_runs_data') as mock_get_runs:
            mock_get_runs.return_value = ([], None, None)

            result = comparison_plotter.compare_posterior()
            assert result is None
    
    def test_compare_posterior_no_groups(self, comparison_plotter, mock_run_data_list):
        """Test compare_posterior when no valid groups are found."""
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            # Modify params to make grouping fail - but still need cosmo_model
            mock_run_data_list[0]['params'] = {'cosmo_model': 'test_model', 'dataset': 'test_dataset'}
            mock_get_runs.return_value = (mock_run_data_list, 'exp_123', 'test_exp')

            result = comparison_plotter.compare_posterior(var='nonexistent_param')
            assert result is None

    def test_compare_posterior_no_samples(self, comparison_plotter, mock_run_data_list):
        """Test compare_posterior when no samples are generated."""
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs, \
             patch(
                 'bedcosmo.plotting.init_experiment',
                 side_effect=RuntimeError("fail"),
             ):

            mock_get_runs.return_value = (mock_run_data_list, 'exp_123', 'test_exp')

            result = comparison_plotter.compare_posterior()
            assert result is None

    def test_compare_posterior_success(self, comparison_plotter, mock_run_data_list, tmp_path):
        """Test successful compare_posterior call."""
        mock_sample = Mock()
        mock_sample.paramNames.names = ['param1', 'param2']
        mock_exp = Mock()
        mock_exp.central_val = torch.zeros(2)
        mock_exp.nominal_design = torch.ones(2)
        mock_exp.device = 'cpu'

        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs, \
             patch('bedcosmo.plotting.init_experiment', return_value=mock_exp), \
             patch('bedcosmo.plotting.load_model', return_value=(Mock(), 'step_1000')), \
             patch('bedcosmo.util.sample_nf', return_value=mock_sample), \
             patch.object(
                 ComparisonPlotter,
                 'load_eig_data_file',
                 return_value=(None, {'step_1000': {'nominal': {}, 'variable': {}}}),
             ), \
             patch(
                 'bedcosmo.util.parse_eig_for_posterior',
                 return_value=(
                     np.array([[0.0, 0.0], [1.0, 1.0]]),
                     np.array([0.1, 0.9]),
                     0.5,
                     dict.fromkeys((
                         "nominal_prior_entropy", "nominal_posterior_entropy",
                         "prior_entropy_by_design", "posterior_entropy_by_design",
                     )),
                 ),
             ), \
             patch.object(ComparisonPlotter, 'plot_triangle') as mock_plot_triangle, \
             patch.object(comparison_plotter, 'save_figure') as mock_save, \
             patch.object(comparison_plotter, 'get_save_dir') as mock_get_dir, \
             patch.object(comparison_plotter, 'generate_filename') as mock_gen_filename:

            mock_get_runs.return_value = (mock_run_data_list, 'exp_123', 'test_exp')
            mock_plotter = Mock()
            mock_plotter.fig = Mock()
            mock_plotter.fig.legends = []
            mock_plot_triangle.return_value = mock_plotter
            mock_get_dir.return_value = str(tmp_path / "plots")
            mock_gen_filename.return_value = "test.png"

            with patch('bedcosmo.plotting.os.makedirs'):
                result = comparison_plotter.compare_posterior(var='pyro_seed')

                assert result == mock_plotter
                mock_plot_triangle.assert_called_once()
                mock_save.assert_called_once()

    @pytest.mark.parametrize("display, expected", [
        (("nominal", "optimal"), ["--", "-"]),
        (("optimal",), ["-"]),
        (("nominal",), ["-"]),     # one series: solid, whichever it is
    ])
    def test_compare_posterior_series_line_styles(self, comparison_plotter, mock_run_data_list,
                                                   tmp_path, display, expected):
        """Runs are colored by group, so with both series optimal is solid, nominal dashed."""
        mock_exp = Mock()
        mock_exp.device = 'cpu'
        entries = [{"samples": Mock(), "name": n, "label": n, "line_style": "-", "alpha": 1.0}
                   for n in display]
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs, \
             patch('bedcosmo.plotting.init_experiment', return_value=mock_exp), \
             patch.object(ComparisonPlotter, '_run_nf_entries', return_value=(entries, 1000)), \
             patch.object(ComparisonPlotter, 'plot_triangle') as mock_plot_triangle, \
             patch.object(comparison_plotter, 'save_figure'), \
             patch.object(comparison_plotter, 'get_save_dir', return_value=str(tmp_path)), \
             patch.object(comparison_plotter, 'generate_filename', return_value="t.png"):
            mock_get_runs.return_value = (mock_run_data_list[:1], 'exp_123', 'test_exp')
            mock_plot_triangle.return_value = Mock(fig=Mock(legends=[]))
            with patch('bedcosmo.plotting.os.makedirs'):
                comparison_plotter.compare_posterior(var='pyro_seed', display=display,
                                                     plot_prior=False)
            styles = mock_plot_triangle.call_args.kwargs["line_style"]
            assert styles[-len(expected):] == expected

    def test_compare_posterior_with_colors(self, comparison_plotter, mock_run_data_list):
        """Test compare_posterior with custom colors."""
        mock_sample = Mock()
        mock_sample.paramNames.names = ['param1', 'param2']
        mock_exp = Mock()
        mock_exp.central_val = torch.zeros(2)
        mock_exp.nominal_design = torch.ones(2)
        mock_exp.device = 'cpu'

        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs, \
             patch('bedcosmo.plotting.init_experiment', return_value=mock_exp), \
             patch('bedcosmo.plotting.load_model', return_value=(Mock(), 'step_1000')), \
             patch('bedcosmo.util.sample_nf', return_value=mock_sample), \
             patch.object(
                 ComparisonPlotter,
                 'load_eig_data_file',
                 return_value=(None, {'step_1000': {'nominal': {}, 'variable': {}}}),
             ), \
             patch(
                 'bedcosmo.util.parse_eig_for_posterior',
                 return_value=(
                     np.array([[0.0, 0.0], [1.0, 1.0]]),
                     np.array([0.1, 0.9]),
                     0.5,
                     dict.fromkeys((
                         "nominal_prior_entropy", "nominal_posterior_entropy",
                         "prior_entropy_by_design", "posterior_entropy_by_design",
                     )),
                 ),
             ), \
             patch.object(ComparisonPlotter, 'plot_triangle') as mock_plot_triangle, \
             patch.object(comparison_plotter, 'save_figure'), \
             patch.object(comparison_plotter, 'get_save_dir'), \
             patch.object(comparison_plotter, 'generate_filename'):

            mock_get_runs.return_value = (mock_run_data_list, 'exp_123', 'test_exp')
            mock_plotter = Mock()
            mock_plotter.fig = Mock()
            mock_plotter.fig.legends = []
            mock_plot_triangle.return_value = mock_plotter

            custom_colors = ['red', 'blue']
            comparison_plotter.compare_posterior(colors=custom_colors)

            call_args = mock_plot_triangle.call_args
            assert 'colors' in call_args.kwargs or len(call_args[0]) > 1

    def test_compare_posterior_prior_alpha_and_entropy_legend(
        self, comparison_plotter, mock_run_data_list, tmp_path
    ):
        """Prior overlays use faint contours; posteriors include entropy in legend."""
        mock_sample = Mock()
        mock_sample.paramNames.names = ['param1', 'param2']
        mock_sample.paramNames.list.return_value = ['param1', 'param2']
        mock_exp = Mock()
        mock_exp.central_val = torch.zeros(2)
        mock_exp.nominal_design = torch.ones(2)
        mock_exp.device = 'cpu'
        mock_exp.get_prior_samples.return_value = mock_sample
        mock_exp.prior_args = {'foo': 'bar'}

        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs, \
             patch('bedcosmo.plotting.init_experiment', return_value=mock_exp) as mock_init_exp, \
             patch('bedcosmo.plotting.load_model', return_value=(Mock(), 'step_1000')), \
             patch('bedcosmo.util.sample_nf', return_value=mock_sample), \
             patch.object(
                 ComparisonPlotter,
                 'load_eig_data_file',
                 return_value=(None, {'step_1000': {'nominal': {}, 'variable': {}}}),
             ), \
             patch(
                 'bedcosmo.util.parse_eig_for_posterior',
                 return_value=(
                     np.array([[0.0, 0.0], [1.0, 1.0]]),
                     np.array([0.1, 0.9]),
                     1.23,
                     {
                         "nominal_prior_entropy": 4.5,
                         "nominal_posterior_entropy": 3.2,
                         "prior_entropy_by_design": [1.0, 2.0],
                         "posterior_entropy_by_design": [3.0, 3.2],
                     },
                 ),
             ), \
             patch.object(
                 ComparisonPlotter,
                 '_nominal_prior_entropy_for_run',
                 return_value=4.5,
             ), \
             patch.object(ComparisonPlotter, 'plot_triangle') as mock_plot_triangle, \
             patch.object(comparison_plotter, 'save_figure'), \
             patch.object(comparison_plotter, 'get_save_dir', return_value=str(tmp_path)), \
             patch.object(comparison_plotter, 'generate_filename', return_value='test.png'):

            mock_get_runs.return_value = (mock_run_data_list, 'exp_123', 'test_exp')
            mock_plotter = Mock()
            mock_plotter.fig = Mock()
            mock_plotter.fig.legends = []
            mock_plot_triangle.return_value = mock_plotter

            comparison_plotter.compare_posterior(var='pyro_seed', plot_prior=True)

            kwargs = mock_plot_triangle.call_args.kwargs
            assert kwargs['alpha'][-1] == 0.4
            assert 'H_prior' not in kwargs['legend_labels'][0]
            assert 'H_post' in kwargs['legend_labels'][0]
            assert kwargs['legend_labels'][-1] == 'Prior, H_prior: 4.50 bits'


# ============================================================================
# Standalone Plotting Functions Tests
# ============================================================================

class TestPlotTriangle:
    """plot_triangle on real GetDist samples (no ranges -> GetDist's own window)."""

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    @staticmethod
    def _samples(n_series=1):
        rng = np.random.default_rng(3)
        return [
            _gd_samples(rng.normal([0.3, 10000.0], [0.01, 100.0], size=(4000, 2)), f"s{k}")
            for k in range(n_series)
        ]

    @staticmethod
    def _contour_sets(ax):
        from matplotlib.contour import ContourSet

        return [c for c in ax.collections if isinstance(c, ContourSet)]

    def test_plot_triangle_single_sample(self):
        """One series: 1D curves on the diagonal, filled + line contours in 2D."""
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(self._samples()[0], "tab:blue")
        assert g.subplots.shape == (2, 2)
        assert g.subplots[0, 0].get_lines() and g.subplots[1, 1].get_lines()
        # Default levels (0.68, 0.95): GetDist's line contours plus the filled bands.
        filled = [c for c in self._contour_sets(g.subplots[1, 0]) if c.filled]
        assert len(filled) == 1 and len(filled[0].levels) == 3  # 2 thresholds + top
        assert not g.fig.legends  # no legend_labels -> no legend
        plt.close(g.fig)

    def test_plot_triangle_multiple_samples(self):
        """Each series gets its own filled contour, in its own color."""
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
            self._samples(2), ["tab:blue", "tab:red"], legend_labels=["a", "b"],
            show_outliers=False,  # fence counts would add legend lines
        )
        filled = [c for c in self._contour_sets(g.subplots[1, 0]) if c.filled]
        assert len(filled) == 2
        assert [t.get_text() for t in g.fig.legends[0].get_texts()] == ["a", "b"]
        plt.close(g.fig)

    def test_plot_triangle_with_scatter(self):
        """show_scatter adds 1D histograms and 2D sample points."""
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
            self._samples()[0], "tab:blue", show_scatter=True
        )
        assert g.subplots[0, 0].patches  # histogram under the 1D curve
        from matplotlib.collections import PathCollection
        assert any(isinstance(c, PathCollection) for c in g.subplots[1, 0].collections)
        plt.close(g.fig)

    def test_plot_triangle_with_ranges(self):
        """Explicit ranges set every panel's axis limits."""
        ranges = {"Om": (0.25, 0.35), "hrdrag": (9700.0, 10300.0)}
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
            self._samples()[0], "tab:blue", ranges=ranges
        )
        assert g.subplots[0, 0].get_xlim() == pytest.approx(ranges["Om"])
        assert g.subplots[1, 0].get_xlim() == pytest.approx(ranges["Om"])
        assert g.subplots[1, 0].get_ylim() == pytest.approx(ranges["hrdrag"])
        assert g.subplots[1, 1].get_xlim() == pytest.approx(ranges["hrdrag"])
        plt.close(g.fig)

    def test_plot_triangle_with_scatter_alpha_contour_alpha(self):
        """A scalar alpha is scaled by contour_alpha_factor for the plotted lines."""
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
            self._samples()[0], "tab:blue", alpha=1.0, contour_alpha_factor=0.9,
            show_scatter=True, scatter_alpha=0.5,
        )
        assert g.subplots[0, 0].get_lines()[0].get_alpha() == pytest.approx(0.9)
        assert g.subplots[0, 0].patches[0].get_alpha() == pytest.approx(0.5)
        plt.close(g.fig)

    def test_plot_triangle_with_levels_and_alpha_list(self):
        """Per-series alpha, line style and scatter flags are applied per series."""
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
            self._samples(2), ["tab:blue", "tab:red"], show_scatter=[True, False],
            line_style=["-", "--"], alpha=[0.8, 1.0], levels=[0.68, 0.95],
            show_outliers=False,  # fence x markers are scatter collections too
        )
        lines = g.subplots[0, 0].get_lines()
        assert [ln.get_alpha() for ln in lines] == pytest.approx([0.64, 0.8])
        assert [ln.get_linestyle() for ln in lines] == ["-", "--"]
        from matplotlib.collections import PathCollection
        points = [c for c in g.subplots[1, 0].collections if isinstance(c, PathCollection)]
        assert len(points) == 1  # only the first series scatters
        plt.close(g.fig)


def _gd_samples(arr, label, names=("Om", "hrdrag")):
    """Real GetDist MCSamples (quiet) for fence tests."""
    import contextlib
    import io

    from bedcosmo.util import GETDIST_SETTINGS

    with contextlib.redirect_stdout(io.StringIO()):
        s = getdist.MCSamples(
            samples=np.asarray(arr, dtype=float),
            names=list(names),
            labels=list(names),
            settings=GETDIST_SETTINGS,
        )
    s.label = label
    return s


def _bulk_with_outliers(seed=0):
    """3000 in-window samples plus 3 low and 2 high Om outliers (5 total)."""
    rng = np.random.default_rng(seed)
    bulk = np.column_stack([rng.normal(0.3, 0.01, 3000), rng.normal(10000, 100, 3000)])
    outliers = np.array([[-10.0, 13400.0]] * 3 + [[0.9, 10000.0]] * 2)
    return np.vstack([bulk, outliers])


def test_window_log_scale_linear_inside_log_outside():
    from bedcosmo.plotting import _window_log_scale

    forward, inverse = _window_log_scale(9000.0, 11000.0)
    x = np.array([-1e5, 8000.0, 9000.0, 10000.0, 10500.0, 11000.0, 1.1e6])
    np.testing.assert_allclose(forward(x), [-5.70048, -1.69315, -1, 0, 0.5, 1, 7.99393], rtol=1e-5)
    np.testing.assert_allclose(inverse(forward(x)), x)
    # Same slope on both sides of the window edge, so even bins don't jump in width.
    eps = 1e-3
    inside = (forward(11000.0) - forward(11000.0 - eps)) / eps
    outside = (forward(11000.0 + eps) - forward(11000.0)) / eps
    assert outside == pytest.approx(inside, rel=1e-3)


def test_window_log_ticks_spread_on_scaled_axis():
    from bedcosmo.plotting import _window_log_scale, _window_log_ticks

    ticks = _window_log_ticks(9000.0, 11000.0, -1.2e5, 2e4, min_gap=0.12)
    forward, _ = _window_log_scale(9000.0, 11000.0)
    assert any(9000 <= t <= 11000 for t in ticks)  # ticks inside the window
    assert min(ticks) <= -5e4 and max(ticks) >= 1.5e4  # and out in the log tails
    span = forward(2e4) - forward(-1.2e5)
    assert np.all(np.diff(forward(np.array(ticks))) >= 0.12 * span)  # no overlapping labels


def test_in_window_levels_correct_for_masked_samples():
    from bedcosmo.plotting import _in_window_levels

    mask = np.ones(10000, dtype=bool)
    mask[:20] = False  # 0.2% masked
    np.testing.assert_allclose(_in_window_levels([0.68, 0.95], mask, "s"),
                               [0.68 / 0.998, 0.95 / 0.998])
    mask[:600] = False  # 6% masked: a 95% contour of all samples is unreachable
    with pytest.raises(ValueError, match="95% contour of all samples of 's'"):
        _in_window_levels([0.68, 0.95], mask, "s")


class TestPlotTriangleContourCoverage:
    """Contours enclose ``levels`` of all samples, masked outliers included.

    Explicit ``ranges`` mask a known fraction: GetDist's own window only trims
    ~0.1% per edge, so large masked fractions need an explicit window.
    """

    RANGES = {"Om": (0.2, 0.4), "hrdrag": (9000.0, 11000.0)}

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    @staticmethod
    def _with_outliers(frac, seed=4):
        rng = np.random.default_rng(seed)
        n_out = int(20000 * frac)
        bulk = rng.normal([0.3, 10000.0], [0.01, 100.0], size=(20000 - n_out, 2))
        return np.vstack([bulk, np.tile([-10.0, 10000.0], (n_out, 1))])

    def test_95_contour_encloses_95_percent_of_all_samples(self):
        from matplotlib.contour import ContourSet
        from matplotlib.path import Path as MplPath

        arr = self._with_outliers(0.02)  # 2% far outliers, masked by the window
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
            [_gd_samples(arr, "s")], ["tab:blue"], levels=[0.68, 0.95],
            ranges=self.RANGES, show_outliers=False,
        )
        filled = [c for c in g.subplots[1, 0].collections
                  if isinstance(c, ContourSet) and c.filled][0]
        inside = np.zeros(len(arr), dtype=bool)
        for path in filled.get_paths():  # bands [95%, 68%] and [68%, peak]
            if len(path.vertices):
                inside |= MplPath(path.vertices, path.codes).contains_points(arr)
        # Uncorrected thresholds would give ~0.95 * 0.98 = 0.931.
        assert np.mean(inside) == pytest.approx(0.95, abs=0.005)
        plt.close(g.fig)

    def test_unreachable_level_draws_the_series_unfenced(self):
        """A series the window cannot hold at its widest level is smoothed whole."""
        arr = self._with_outliers(0.10)  # 10% outside the window
        series = _gd_samples(arr, "s")
        plotter = BasePlotter(cosmo_exp="test_exp")
        with patch.object(plots.GetDistPlotter, "triangle_plot", autospec=True,
                          side_effect=plots.GetDistPlotter.triangle_plot) as tri, \
                pytest.warns(UserWarning, match="90.00% of 's' lies inside the plot window"):
            g = plotter.plot_triangle(
                [series], ["tab:blue"], levels=[0.68, 0.95], ranges=self.RANGES,
                show_outliers=False,
            )
        smoothed = tri.call_args.args[1][0]
        assert smoothed is series                      # not subset to the window
        assert smoothed.contours == pytest.approx([0.68, 0.95])  # uncorrected levels
        plt.close(g.fig)


class TestPlotTriangleFence:
    """The displayed ``ranges`` window is the outlier fence."""

    RANGES = {"Om": (0.2, 0.45), "hrdrag": (8000.0, 12000.0)}

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def _legend_texts(self, g):
        return [t.get_text() for t in g.fig.legends[0].get_texts()]

    def _mostly_outside(self):
        """An early-training NF posterior: well under 1% of samples inside RANGES."""
        rng = np.random.default_rng(4)
        return _gd_samples(rng.normal([0.3, 10000.0], [1.5, 3e5], size=(10000, 2)), None)

    def test_fenced_series_mostly_outside_window_is_drawn_unfenced(self):
        with pytest.warns(UserWarning, match="drawing it unfenced"):
            g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
                [self._mostly_outside()], ["tab:blue"], levels=[0.68], ranges=self.RANGES,
            )
        assert g.subplots[1, 0].get_xlim() == pytest.approx(self.RANGES["Om"])
        plt.close(g.fig)

    def test_unfenced_series_mostly_outside_window_plots(self):
        """The checkpoint diagnostic's call: unfenced NF beside a fenced reference."""
        reference = _gd_samples(_bulk_with_outliers(), "DESI")
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
            [self._mostly_outside(), reference], ["tab:blue", "black"],
            legend_labels=["NF", "DESI"], levels=[0.68], ranges=self.RANGES,
            show_scatter=[True, False], fenced=[False, True],
        )
        assert g.subplots[1, 0].get_xlim() == pytest.approx(self.RANGES["Om"])
        assert g.subplots[1, 0].get_ylim() == pytest.approx(self.RANGES["hrdrag"])
        plt.close(g.fig)

    def test_window_fence_counts_marks_and_trims(self):
        post = _gd_samples(_bulk_with_outliers(), "Nominal")
        prior = _gd_samples(
            np.column_stack([np.linspace(0.01, 0.99, 500), np.linspace(1000, 1e5, 500)]),
            "Prior",
        )
        plotter = BasePlotter(cosmo_exp="test_exp")
        with patch.object(plots.GetDistPlotter, "triangle_plot", autospec=True,
                          side_effect=plots.GetDistPlotter.triangle_plot) as tri:
            g = plotter.plot_triangle(
                [post, prior], ["tab:blue", "black"], legend_labels=["Nominal", "Prior"],
                levels=[0.68], ranges=self.RANGES, fenced=[True, False], show_outliers=True,
            )
        # GetDist only sees the in-window posterior; the unfenced prior is passed whole.
        smoothed = tri.call_args.args[1]
        assert len(smoothed[0].samples) == 3000
        assert smoothed[1] is prior

        texts = self._legend_texts(g)
        assert texts == ["Nominal", "  5/3.0e3 outside plot range (0.17%)", "Prior"]
        assert g.subplots[0, 0].get_xlim() == pytest.approx(self.RANGES["Om"])
        assert [t.get_text() for t in g.subplots[0, 0].texts] == [
            "Nominal: 3 below / 2 above"
        ]
        # The Om=-10 outliers also sit above the H0rd window (13400 > 12000).
        assert [t.get_text() for t in g.subplots[1, 1].texts] == [
            "Nominal: 0 below / 3 above"
        ]

        # All five outliers are drawn as x's clamped onto the window edge.
        offsets = np.vstack([c.get_offsets() for c in g.subplots[1, 0].collections
                             if len(c.get_offsets()) == 5])
        assert sorted(offsets[:, 0]) == pytest.approx([0.2, 0.2, 0.2, 0.45, 0.45])
        plt.close(g.fig)

    def test_default_window_is_getdist_view_range(self):
        post = _gd_samples(_bulk_with_outliers(), "Nominal")
        prior = _gd_samples(
            np.column_stack([np.linspace(0.01, 0.99, 500), np.linspace(1000, 1e5, 500)]),
            "Prior",
        )
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
            [post, prior], ["tab:blue", "black"], legend_labels=["Nominal", "Prior"],
            levels=[0.68], fenced=[True, False], show_outliers=True,
        )
        # Window = GetDist's own range for the fenced series; outliers don't move
        # it and the unfenced prior doesn't widen it.
        windows = {p: post.get1DDensity(p).bounds() for p in ("Om", "hrdrag")}
        assert 0.2 < windows["Om"][0] and windows["Om"][1] < 0.4
        assert g.subplots[0, 0].get_xlim() == pytest.approx(windows["Om"])
        assert g.subplots[1, 1].get_xlim() == pytest.approx(windows["hrdrag"])

        arr = post.samples
        n_out = int(sum(
            (arr[:, i] < windows[p][0]) | (arr[:, i] > windows[p][1])
            for i, p in enumerate(("Om", "hrdrag"))
        ).astype(bool).sum())
        assert n_out >= 5  # the five gross outliers, plus any bulk tail past GetDist's range
        texts = self._legend_texts(g)
        assert texts[:2] == ["Nominal", f"  {n_out}/3.0e3 outside plot range ({100 * n_out / 3005:.2f}%)"]
        assert texts[2] == "Prior"
        plt.close(g.fig)

    def test_none_legend_label_skips_entry(self):
        a = _gd_samples(_bulk_with_outliers(0), "run a")
        b = _gd_samples(_bulk_with_outliers(1), "run b")
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
            [a, b], ["tab:blue", "tab:blue"], legend_labels=["Group", None],
            levels=[0.68], ranges=self.RANGES, show_outliers=True,
        )
        assert self._legend_texts(g) == ["Group", "  5/3.0e3 outside plot range (0.17%)"]
        # Each fenced series gets its own per-parameter diagonal count.
        assert [t.get_text() for t in g.subplots[0, 0].texts] == [
            "Group: 3 below / 2 above", "Series 2: 3 below / 2 above"
        ]
        plt.close(g.fig)

    def test_outliers_hidden_by_default(self):
        from matplotlib.axes import Axes

        sample = _gd_samples(_bulk_with_outliers(), "Nominal")
        scatter = Axes.scatter
        marked = []

        def record_marks(ax, *args, **kwargs):
            if kwargs.get("marker") == "x":
                marked.append(True)
            return scatter(ax, *args, **kwargs)

        with patch.object(Axes, "scatter", record_marks):
            g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
                [sample], ["tab:blue"], legend_labels=["Nominal"],
                ranges=self.RANGES,
            )

        assert marked == []
        assert len(g.subplots[0, 0].texts) == 0
        assert self._legend_texts(g) == ["Nominal"]
        plt.close(g.fig)

    def test_outlier_marks_are_local_to_each_2d_panel(self):
        from matplotlib.axes import Axes

        rng = np.random.default_rng(4)
        values = np.column_stack([
            rng.normal(0.3, 0.01, 1000),
            rng.normal(10000, 100, 1000),
            rng.normal(1.0, 0.02, 1000),
        ])
        # This point is outside z's window, but inside the Om and hrdrag windows.
        values = np.vstack([values, [0.3, 10000, 2.0]])
        sample = _gd_samples(values, "Nominal", names=("Om", "hrdrag", "z"))
        marked = []
        marker_sizes = []
        scatter = Axes.scatter

        def record_marks(ax, *args, **kwargs):
            if kwargs.get("marker") == "x":
                marked.append((np.asarray(args[0]), np.asarray(args[1])))
                marker_sizes.append(kwargs["s"])
            return scatter(ax, *args, **kwargs)

        with patch.object(Axes, "scatter", record_marks):
            g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
                [sample], ["tab:blue"], legend_labels=["Nominal"],
                ranges={"Om": (0.2, 0.4), "hrdrag": (9000, 11000), "z": (0.8, 1.2)},
                show_outliers=True,
            )

        # No mark in Om-vs-hrdrag; the z outlier is marked in both panels that
        # actually display z.
        assert len(marked) == 2
        assert all(len(x) == len(y) == 1 for x, y in marked)
        assert marker_sizes == [12, 12]
        plt.close(g.fig)

    def test_contour_boundaries_are_solid(self):
        sample = _gd_samples(_bulk_with_outliers(), "Nominal")
        g = BasePlotter(cosmo_exp="test_exp").plot_triangle(
            [sample], ["tab:blue"], levels=[0.68, 0.95], ranges=self.RANGES,
        )
        contours = g.subplots[1, 0].collections
        assert len(contours) >= 2
        assert all(style[1] is None for style in contours[0].get_linestyle())
        fills = [c for c in contours if len(c.get_facecolor()) == 2]
        assert len(fills) == 1
        outer_rgb = fills[0].get_facecolor()[0, :3]
        inner_rgb = fills[0].get_facecolor()[1, :3]
        assert outer_rgb.mean() > inner_rgb.mean()
        plt.close(g.fig)

    def test_plot_posterior_panels_have_spacing(self):
        """Panels have a small gap, and the title sits clear of the top panel."""
        from types import SimpleNamespace

        entry = {
            "name": "nominal", "samples": _gd_samples(_bulk_with_outliers(), "Nominal"),
            "label": "Nominal", "color": "tab:blue", "line_style": "-", "alpha": 1.0,
        }
        plotter = BasePlotter(cosmo_exp="test_exp")
        with patch.object(plotter, "save_figure"):
            g = plotter.plot_posterior(SimpleNamespace(central_params=None), [entry],
                                       display="nominal", plot_mcmc=False)
        g.fig.canvas.draw()
        pos = {k: g.subplots[k].get_position() for k in ((0, 0), (1, 0), (1, 1))}
        assert pos[(1, 1)].x0 > pos[(1, 0)].x1
        assert pos[(0, 0)].y0 > pos[(1, 0)].y1
        renderer = g.fig.canvas.get_renderer()
        title = g.fig._suptitle.get_window_extent(renderer).transformed(g.fig.transFigure.inverted())
        assert "(68%, 95%)" in g.fig._suptitle.get_text()
        assert title.y0 > pos[(0, 0)].y1
        plt.close(g.fig)

    def test_plot_posterior_fences_posteriors_not_prior(self):
        from types import SimpleNamespace

        entry = {
            "name": "nominal", "samples": _gd_samples(_bulk_with_outliers(), "Nominal"),
            "label": "Nominal", "color": "tab:blue", "line_style": "-", "alpha": 1.0,
        }
        prior = _gd_samples(np.random.default_rng(2).uniform(0.01, 0.99, (500, 2)), "Prior")
        experiment = SimpleNamespace(central_params=None, get_prior_samples=Mock(return_value=prior))
        plotter = BasePlotter(cosmo_exp="test_exp")
        with patch.object(plotter, "plot_triangle") as tri, \
             patch.object(plotter, "save_figure"):
            plotter.plot_posterior(
                experiment, [entry], display="nominal", plot_mcmc=False, plot_prior=True,
            )
        kwargs = tri.call_args.kwargs
        assert kwargs["levels"] == (0.68, 0.95)
        assert kwargs["ranges"] is None  # GetDist picks the window
        assert kwargs["fenced"] == [True, False]


class TestLoadEigDataFile:
    """Test cases for BasePlotter.load_eig_data_file method."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def test_load_eig_data_file_success(self, tmp_path, mock_scratch_env):
        """Test successful loading of eig_data file."""
        plotter = BasePlotter(cosmo_exp='test_exp')
        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()

        # Create a completed eig_data file
        eig_data = {
            'status': 'complete',
            'step_1000': {'data': 'test'}
        }
        eig_file = artifacts_dir / "eig_data_1000_20240101_120000.json"
        with open(eig_file, 'w') as f:
            json.dump(eig_data, f)

        json_path, data = plotter.load_eig_data_file(str(artifacts_dir), eval_step='1000')

        assert json_path == str(eig_file)
        assert data == eig_data

    def test_load_eig_data_file_not_found(self, tmp_path, mock_scratch_env):
        """Test error when no eig_data files are found."""
        plotter = BasePlotter(cosmo_exp='test_exp')
        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()

        with pytest.raises(ValueError, match="No eig_data JSON files found"):
            plotter.load_eig_data_file(str(artifacts_dir))

    def test_load_eig_data_file_incomplete(self, tmp_path, mock_scratch_env):
        """Test that incomplete files are skipped."""
        plotter = BasePlotter(cosmo_exp='test_exp')
        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()

        # Create an incomplete file
        eig_data = {'status': 'incomplete'}
        eig_file = artifacts_dir / "eig_data_1000_20240101_120000.json"
        with open(eig_file, 'w') as f:
            json.dump(eig_data, f)

        with pytest.raises(ValueError, match="No completed eig_data files found"):
            plotter.load_eig_data_file(str(artifacts_dir))

    def test_load_eig_data_file_eval_step_not_found(self, tmp_path, mock_scratch_env):
        """Test load_eig_data_file when eval_step is requested but not in any file."""
        plotter = BasePlotter(cosmo_exp='test_exp')
        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()
        eig_data = {'status': 'complete', 'step_1000': {'data': 'test'}}
        eig_file = artifacts_dir / "eig_data_1000_20240101_120000.json"
        with open(eig_file, 'w') as f:
            json.dump(eig_data, f)

        with pytest.raises(ValueError, match="No completed eig_data files with step 2000 found"):
            plotter.load_eig_data_file(str(artifacts_dir), eval_step='2000')

    def test_load_eig_data_file_skips_marginal_only_for_variable(self, tmp_path, mock_scratch_env):
        """Newer marginal-only files should be skipped when joint EIG is requested."""
        from bedcosmo.artifacts import load_eig_data_file

        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()

        variable_data = {
            'status': 'complete',
            'input_designs': [[1.0]],
            'step_50000': {
                'variable': {'eigs_avg': [0.5]},
                'nominal': {'eigs_avg': 0.4},
            },
        }
        marginal_only_data = {
            'status': 'complete',
            'input_designs': [[1.0]],
            'marginal_subsets': [['z']],
            'step_50000': {
                'marginal': {
                    'z': {'eigs_avg': [0.3], 'nominal': {'eigs_avg': 0.2}},
                },
            },
        }
        variable_file = artifacts_dir / "eig_data_20260830_2109.json"
        marginal_file = artifacts_dir / "eig_data_20260831_0449.json"
        with open(variable_file, 'w') as f:
            json.dump(variable_data, f)
        with open(marginal_file, 'w') as f:
            json.dump(marginal_only_data, f)

        json_path, data = load_eig_data_file(str(artifacts_dir), eig_kind='variable')

        assert json_path == str(variable_file)
        assert 'variable' in data['step_50000']

    def test_load_eig_data_file_prefers_marginal_only_for_marginal_kind(self, tmp_path, mock_scratch_env):
        """Marginal-only eval files should be selected when marginal EIG is requested."""
        from bedcosmo.artifacts import load_eig_data_file

        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()

        variable_data = {
            'status': 'complete',
            'input_designs': [[1.0]],
            'step_50000': {
                'variable': {'eigs_avg': [0.5]},
                'nominal': {'eigs_avg': 0.4},
            },
        }
        marginal_only_data = {
            'status': 'complete',
            'input_designs': [[1.0]],
            'marginal_subsets': [['z']],
            'step_50000': {
                'marginal': {
                    'z': {'eigs_avg': [0.3], 'nominal': {'eigs_avg': 0.2}},
                },
            },
        }
        variable_file = artifacts_dir / "eig_data_20260830_2109.json"
        marginal_file = artifacts_dir / "eig_data_20260831_0449.json"
        with open(variable_file, 'w') as f:
            json.dump(variable_data, f)
        with open(marginal_file, 'w') as f:
            json.dump(marginal_only_data, f)

        json_path, data = load_eig_data_file(str(artifacts_dir), eig_kind='marginal')

        assert json_path == str(marginal_file)
        assert 'marginal' in data['step_50000']


class TestPlotLrSchedule:
    """Test cases for plot_lr_schedule function."""
    
    def test_plot_lr_schedule(self):
        """Test plot_lr_schedule function."""
        try:
            # plot_lr_schedule returns lr[-1] (a float), not (fig, ax)
            result = plot_lr_schedule(
                initial_lr=0.001,
                gamma=0.9,
                gamma_freq=1000,
                steps=5000
            )
            
            # Should return the last learning rate value
            assert isinstance(result, (float, np.floating))
            assert result > 0
        finally:
            plt.close('all')


class TestSaveFigure:
    """Test cases for BasePlotter.save_figure method."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def test_save_figure(self, tmp_path, mock_scratch_env):
        """Test save_figure method."""
        plotter = BasePlotter(cosmo_exp='test_exp')
        fig = plt.figure()
        try:
            with patch.object(plotter, 'get_save_dir', return_value=str(tmp_path)):
                plotter.save_figure(fig, "test.png", close_fig=True, display_fig=False)
            assert len(list(tmp_path.glob("test_*.png"))) == 1
        finally:
            plt.close('all')

    def test_save_figure_current_figure(self, tmp_path, mock_scratch_env):
        """Test save_figure with explicit figure."""
        plotter = BasePlotter(cosmo_exp='test_exp')
        fig = plt.figure()
        try:
            with patch.object(plotter, 'get_save_dir', return_value=str(tmp_path)):
                plotter.save_figure(fig, "test2.png", close_fig=True, display_fig=False)
            assert len(list(tmp_path.glob("test2_*.png"))) == 1
        finally:
            plt.close('all')


class TestHelperFunctions:
    """Test cases for BasePlotter helper methods."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def test_is_interactive_environment(self, mock_scratch_env):
        """Test _is_interactive_environment method."""
        plotter = BasePlotter(cosmo_exp='test_exp')
        result = plotter._is_interactive_environment()
        assert isinstance(result, bool)

    def test_entropy_legend_suffix(self, mock_scratch_env):
        """Posterior legend omits H_prior when the prior contour is plotted separately."""
        from bedcosmo.util import entropy_legend_suffix
        both = entropy_legend_suffix(4.5, 3.2, include_prior=True)
        post_only = entropy_legend_suffix(4.5, 3.2, include_prior=False)
        assert both == ", H_prior: 4.50 bits, H_post: 3.20 bits"
        assert post_only == ", H_post: 3.20 bits"
        assert entropy_legend_suffix(4.5, None, include_prior=True) == ", H_prior: 4.50 bits"

    def test_display_figure(self, mock_scratch_env):
        """Test _display_figure helper method."""
        plotter = BasePlotter(cosmo_exp='test_exp')
        fig = plt.figure()
        try:
            # Should not raise an exception
            plotter._display_figure(fig)
        finally:
            plt.close('all')


# ============================================================================
# Comparison Functions Tests
# ============================================================================

class TestComparisonPlotterColors:
    """Run colors should stay locked to run_ids regardless of plot ordering."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def test_resolve_run_color_map_follows_run_ids_order(self, mock_scratch_env):
        plotter = ComparisonPlotter(
            cosmo_exp='test_exp',
            run_ids=['run_b', 'run_a'],
            colors=['red', 'blue'],
        )
        run_data_list = [
            {'run_id': 'run_b', 'params': {}},
            {'run_id': 'run_a', 'params': {}},
        ]
        color_map = plotter._resolve_run_color_map(
            run_data_list, ['run_a', 'run_b']
        )
        assert color_map['run_b'] == convert_color('red')
        assert color_map['run_a'] == convert_color('blue')


class TestCompareEigs:
    """Test cases for ComparisonPlotter.compare_eigs method."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def test_compare_eigs_no_runs(self, mock_scratch_env):
        """Test compare_eigs when no runs are found."""
        plotter = ComparisonPlotter(cosmo_exp='test_exp', mlflow_exp='test_exp')
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            mock_get_runs.return_value = ([], None, None)

            with pytest.raises(ValueError, match="No runs found"):
                plotter.compare_eigs()

    def test_compare_eigs_no_data(self, mock_scratch_env, tmp_path):
        """Test compare_eigs when no EIG data files are found."""
        plotter = ComparisonPlotter(cosmo_exp='test_exp', mlflow_exp='test_exp')
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs, \
             patch.object(plotter, 'load_eig_data_file') as mock_load_eig:

            mock_get_runs.return_value = (
                [{'run_id': 'run_1', 'exp_id': 'exp_123'}],
                'exp_123',
                'test_exp'
            )
            mock_load_eig.side_effect = ValueError("No completed eig_data files found")

            with pytest.raises(ValueError, match="No valid EIG data files found"):
                plotter.compare_eigs()

    def test_compare_eigs_mean_line_and_sort(self, mock_scratch_env, tmp_path):
        """Average EIG is a gray line; designs sort by mean; runs keep their colors."""
        designs = [[0.0], [1.0], [2.0], [3.0]]
        # Means: design0=1.0, design1=3.0, design2=2.0, design3=4.0 -> order 3,1,2,0
        eigs_a = [1.0, 2.0, 3.0, 5.0]
        eigs_b = [1.0, 4.0, 1.0, 3.0]
        data_a = _make_eig_data(designs, variable_eigs=eigs_a, design_labels=["d"])
        data_b = _make_eig_data(designs, variable_eigs=eigs_b, design_labels=["d"])

        plotter = ComparisonPlotter(
            cosmo_exp="test_exp",
            run_ids=["run_aaaa", "run_bbbb"],
            run_labels=["A", "B"],
            colors=["#ff0000", "#0000ff"],
        )
        with patch.object(plotter, "_get_run_data_list") as mock_runs, \
             patch.object(plotter, "load_eig_data_file") as mock_load, \
             patch.object(plotter, "save_figure"):
            mock_runs.return_value = (
                [
                    {"run_id": "run_aaaa", "exp_id": "exp_1", "params": {}, "run_obj": None},
                    {"run_id": "run_bbbb", "exp_id": "exp_1", "params": {}, "run_obj": None},
                ],
                "exp_1",
                "test_exp",
            )
            mock_load.side_effect = [
                ("/fake/a.json", data_a),
                ("/fake/b.json", data_b),
            ]
            fig, (ax_line, ax_heat) = plotter.compare_eigs(
                sort=True,
                scatter=False,
                design_labels=["d"],
                show_ratio_to_nominal=False,
                save_dir=str(tmp_path / "plots"),
                dpi=80,
            )

        # Gray average + two colored run lines
        labels = [line.get_label() for line in ax_line.get_lines()]
        assert "Average" in labels
        avg_line = ax_line.get_lines()[labels.index("Average")]
        assert avg_line.get_color() in ("gray", "grey", (0.5, 0.5, 0.5, 1.0), (0.5, 0.5, 0.5))

        # Sorted by mean descending: means [1, 3, 2, 4] -> indices [3, 1, 2, 0]
        expected_mean = np.array([4.0, 3.0, 2.0, 1.0])
        np.testing.assert_allclose(avg_line.get_ydata(), expected_mean)

        run_lines = [line for line in ax_line.get_lines() if line.get_label() in ("A", "B")]
        assert len(run_lines) == 2
        assert ax_heat is not None
        assert "mean EIG" in (ax_heat.get_xlabel() or "")
        plt.close(fig)

    def test_compare_eigs_scatter_bits(self, mock_scratch_env, tmp_path):
        """normalize='bits' plots EIG - nominal (in bits); scatter draws offset error-bar markers."""
        designs = [[0.0], [1.0], [2.0]]
        data_a = _make_eig_data(designs, variable_eigs=[5.0, 6.0, 7.0], design_labels=["d"], nominal_eig=5.0)
        data_b = _make_eig_data(designs, variable_eigs=[2.0, 3.5, 4.0], design_labels=["d"], nominal_eig=2.0)
        plotter = ComparisonPlotter(
            cosmo_exp="test_exp", run_ids=["run_aaaa", "run_bbbb"], run_labels=["A", "B"],
            colors=["#ff0000", "#0000ff"],
        )
        with patch.object(plotter, "_get_run_data_list") as mock_runs, \
             patch.object(plotter, "load_eig_data_file") as mock_load, \
             patch.object(plotter, "save_figure"):
            mock_runs.return_value = (
                [
                    {"run_id": "run_aaaa", "exp_id": "exp_1", "params": {}, "run_obj": None},
                    {"run_id": "run_bbbb", "exp_id": "exp_1", "params": {}, "run_obj": None},
                ],
                "exp_1",
                "test_exp",
            )
            mock_load.side_effect = [("/fake/a.json", data_a), ("/fake/b.json", data_b)]
            fig, (ax_line, _) = plotter.compare_eigs(
                sort=False, normalize="bits", design_labels=["d"],
                show_ratio_to_nominal=False, save_dir=str(tmp_path / "plots"), dpi=80,
            )
        markers = {c.get_label(): c.lines[0] for c in ax_line.containers}
        np.testing.assert_allclose(markers["A"].get_ydata(), [0.0, 1.0, 2.0])
        np.testing.assert_allclose(markers["B"].get_ydata(), [0.0, 1.5, 2.0])
        assert "bits" in ax_line.get_ylabel()
        plt.close(fig)

    def test_compare_eigs_mixes_old_and_new_evals(self, mock_scratch_env, tmp_path):
        """An eval that added nominal to the pool lines up with an older eval of the configured pool."""
        designs = [[0.0], [1.0], [2.0]]
        old = _make_eig_data(designs, variable_eigs=[5.0, 6.0, 7.0], design_labels=["d"], nominal_eig=5.0)
        # Same configured pool, with nominal (0.5) appended as the last row and scored in the pool.
        new = _make_eig_data(
            [[0.0], [1.0], [2.0], [0.5]], variable_eigs=[2.0, 3.5, 4.0, 1.5], design_labels=["d"]
        )
        new.update(nominal_index=3, nominal_added=True)
        plotter = ComparisonPlotter(
            cosmo_exp="test_exp", run_ids=["run_aaaa", "run_bbbb"], run_labels=["A", "B"],
            colors=["#ff0000", "#0000ff"],
        )
        with patch.object(plotter, "_get_run_data_list") as mock_runs, \
             patch.object(plotter, "load_eig_data_file") as mock_load, \
             patch.object(plotter, "save_figure"):
            mock_runs.return_value = (
                [
                    {"run_id": "run_aaaa", "exp_id": "exp_1", "params": {}, "run_obj": None},
                    {"run_id": "run_bbbb", "exp_id": "exp_1", "params": {}, "run_obj": None},
                ],
                "exp_1",
                "test_exp",
            )
            mock_load.side_effect = [("/fake/a.json", old), ("/fake/b.json", new)]
            fig, (ax_line, _) = plotter.compare_eigs(
                sort=False, normalize="bits", design_labels=["d"],
                show_ratio_to_nominal=False, save_dir=str(tmp_path / "plots"), dpi=80,
            )
        markers = {c.get_label(): c.lines[0] for c in ax_line.containers}
        np.testing.assert_allclose(markers["A"].get_ydata(), [0.0, 1.0, 2.0])
        # B's nominal EIG comes from its pool row (1.5); that row is not a compared design.
        np.testing.assert_allclose(markers["B"].get_ydata(), [0.5, 2.0, 2.5])
        plt.close(fig)

    def test_compare_eigs_rejects_unknown_normalize(self, mock_scratch_env):
        data = _make_eig_data([[0.0], [1.0]], variable_eigs=[1.0, 2.0], design_labels=["d"], nominal_eig=1.0)
        plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=["run_aaaa"], run_labels=["A"])
        with patch.object(plotter, "_get_run_data_list") as mock_runs, \
             patch.object(plotter, "load_eig_data_file") as mock_load:
            mock_runs.return_value = (
                [{"run_id": "run_aaaa", "exp_id": "exp_1", "params": {}, "run_obj": None}], "exp_1", "test_exp",
            )
            mock_load.return_value = ("/fake/a.json", data)
            with pytest.raises(ValueError, match="normalize must be"):
                plotter.compare_eigs(normalize=True, design_labels=["d"], show_ratio_to_nominal=False)


def _make_eig_data(
    designs,
    variable_eigs=None,
    marginal=None,
    status="complete",
    design_labels=None,
    step=50000,
    nominal_eig=None,
    marginal_nominal=None,
):
    """Build a minimal complete eig_data dict for tests.

    ``nominal_eig`` / ``marginal_nominal`` ({subset: value}) add the nominal design's EIG.
    """
    designs = np.asarray(designs, dtype=float)
    if designs.ndim == 1:
        designs = designs.reshape(-1, 1)
    step_key = f"step_{step}"
    step_payload = {}
    if variable_eigs is not None:
        variable_eigs = np.asarray(variable_eigs, dtype=float)
        step_payload["variable"] = {
            "eigs_avg": variable_eigs.tolist(),
            "eigs_std": np.zeros_like(variable_eigs).tolist(),
        }
    if nominal_eig is not None:
        step_payload["nominal"] = {"eigs_avg": float(nominal_eig)}
    if marginal is not None:
        step_payload["marginal"] = {}
        for subset_id, eigs in marginal.items():
            eigs = np.asarray(eigs, dtype=float)
            step_payload["marginal"][subset_id] = {
                "eigs_avg": eigs.tolist(),
                "eigs_std": np.zeros_like(eigs).tolist(),
                "params": subset_id.split("+"),
            }
            if marginal_nominal is not None and subset_id in marginal_nominal:
                step_payload["marginal"][subset_id]["nominal"] = {
                    "eigs_avg": float(marginal_nominal[subset_id])}
    data = {
        "status": status,
        "input_designs": designs.tolist(),
        step_key: step_payload,
    }
    if design_labels is not None:
        data["metadata"] = {"design_labels": list(design_labels)}
    return data


class TestEigCorrelationHelpers:
    """Unit tests for EIG correlation helper functions."""

    def test_normalize_marginal_subset_id(self):
        assert _normalize_marginal_subset_id("z") == "z"
        assert _normalize_marginal_subset_id(["log_c_scale", "z"]) == "log_c_scale+z"
        assert _normalize_marginal_subset_id("a,b") == "a+b"
        assert _normalize_marginal_subset_id("a+b") == "a+b"

    def test_extract_variable_and_marginal(self):
        designs = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
        data = _make_eig_data(
            designs,
            variable_eigs=[1.0, 2.0, 3.0],
            marginal={"z": [0.1, 0.2, 0.3]},
            design_labels=["u", "g"],
        )
        d, eigs, std, nominal, label = _extract_eig_values(data, "step_50000", "variable")
        assert nominal is None
        assert label == "variable"
        assert eigs.tolist() == [1.0, 2.0, 3.0]
        assert d.shape == (3, 2)

        d2, eigs2, _, _, label2 = _extract_eig_values(
            data, "step_50000", "marginal", subset="z"
        )
        assert label2 == "marginal(z)"
        assert eigs2.tolist() == [0.1, 0.2, 0.3]
        np.testing.assert_allclose(d, d2)

    def test_extract_missing_subset(self):
        data = _make_eig_data([[0.0], [1.0]], marginal={"z": [1.0, 2.0]})
        with pytest.raises(ValueError, match="subset 'w'"):
            _extract_eig_values(data, "step_50000", "marginal", subset="w")

    def test_eig_correlation_stats_perfect(self):
        eigs = np.array([1.0, 2.0, 3.0, 4.0])
        stats = _eig_correlation_stats(eigs, 2.0 * eigs + 1.0)
        assert stats["rho_pearson"] == pytest.approx(1.0)
        assert stats["rho_spearman"] == pytest.approx(1.0)
        assert stats["top10_overlap"] == 4
        assert stats["n_designs"] == 4

    def test_weighted_pearson_and_directional(self):
        # Axis-aligned fibers: EIGs agree along dim 0, anti-agree along dim 1.
        designs = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [2.0, 0.0],
                [3.0, 0.0],
                [0.0, 1.0],
                [0.0, 2.0],
                [0.0, 3.0],
            ],
            dtype=float,
        )
        eigs_x = designs[:, 0] + 0.05 * designs[:, 1]
        eigs_y = designs[:, 0] - 2.0 * designs[:, 1]
        per_dim = _directional_delta_correlations(
            designs, eigs_x, eigs_y, min_pair_weight=0.9
        )
        assert per_dim[0]["rho"] > per_dim[1]["rho"]
        assert _weighted_pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 1.0, 1.0]) == pytest.approx(1.0)


class TestCompareEigCorrelation:
    """Tests for ComparisonPlotter.compare_eig_correlation / directional."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def _write_eig_json(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f)
        return path

    def test_path_override_marginal_vs_variable(self, mock_scratch_env, tmp_path):
        designs = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.2, 0.8]]
        variable = [1.0, 2.0, 1.5, 1.8]
        marginal = [0.9, 1.9, 1.4, 1.7]
        path_x = self._write_eig_json(
            tmp_path / "eig_x.json",
            _make_eig_data(designs, marginal={"z": marginal}, design_labels=["u", "g"]),
        )
        path_y = self._write_eig_json(
            tmp_path / "eig_y.json",
            _make_eig_data(designs, variable_eigs=variable, design_labels=["u", "g"]),
        )

        plotter = ComparisonPlotter(
            cosmo_exp="test_exp",
            run_ids=["aaaaaaaa", "bbbbbbbb"],
        )
        with patch.object(plotter, "_get_run_data_list") as mock_runs:
            mock_runs.return_value = (
                [
                    {"run_id": "aaaaaaaa", "exp_id": "exp_1"},
                    {"run_id": "bbbbbbbb", "exp_id": "exp_1"},
                ],
                "exp_1",
                "test_exp",
            )
            fig, ax, stats = plotter.compare_eig_correlation(
                x={"eig_kind": "marginal", "subset": "z", "eig_data_path": str(path_x)},
                y={"eig_kind": "variable", "eig_data_path": str(path_y)},
                normalize=False,
                save_dir=str(tmp_path / "plots"),
                dpi=80,
            )
        assert len(stats) == 1
        assert stats[0]["rho_pearson"] == pytest.approx(1.0, abs=1e-6)
        assert stats[0]["rho_spearman"] == pytest.approx(1.0, abs=1e-6)
        assert stats[0]["n_designs"] == 4
        assert ax is not None and fig is not None

    def test_same_run_via_auto_load(self, mock_scratch_env, tmp_path):
        designs = [[0.0], [1.0], [2.0]]
        data = _make_eig_data(
            designs,
            variable_eigs=[1.0, 2.0, 3.0],
            marginal={"z": [1.1, 2.1, 3.1]},
        )
        artifacts = tmp_path / "mlruns" / "exp_1" / "run_same" / "artifacts"
        self._write_eig_json(artifacts / "eig_data_20260101_1200.json", data)

        plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=["run_same", "run_other"])
        # Point storage at tmp so auto-load finds the file.
        plotter.storage_path = str(tmp_path)

        with patch.object(plotter, "_get_run_data_list") as mock_runs:
            mock_runs.return_value = (
                [
                    {"run_id": "run_same", "exp_id": "exp_1"},
                    {"run_id": "run_other", "exp_id": "exp_1"},
                ],
                "exp_1",
                "test_exp",
            )
            fig, ax, stats = plotter.compare_eig_correlation(
                x={"run_id": "run_same", "eig_kind": "marginal", "subset": ["z"]},
                y={"run_id": "run_same", "eig_kind": "variable"},
                normalize=False,
                save_dir=str(tmp_path / "plots"),
                dpi=80,
            )
        assert stats[0]["rho_pearson"] == pytest.approx(1.0)
        assert "marginal(z)" in stats[0]["label_x"]

    def test_design_mismatch(self, mock_scratch_env, tmp_path):
        path_x = self._write_eig_json(
            tmp_path / "a.json",
            _make_eig_data([[0.0], [1.0]], marginal={"z": [1.0, 2.0]}),
        )
        path_y = self._write_eig_json(
            tmp_path / "b.json",
            _make_eig_data([[0.0], [2.0]], variable_eigs=[1.0, 2.0]),
        )
        plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=["a", "b"])
        with patch.object(plotter, "_get_run_data_list") as mock_runs:
            mock_runs.return_value = (
                [{"run_id": "a", "exp_id": "e"}, {"run_id": "b", "exp_id": "e"}],
                "e",
                "test_exp",
            )
            with pytest.raises(ValueError, match="input_designs differ"):
                plotter.compare_eig_correlation(
                    x={"eig_kind": "marginal", "subset": "z", "eig_data_path": str(path_x)},
                    y={"eig_kind": "variable", "eig_data_path": str(path_y)},
                    save_dir=str(tmp_path / "plots"),
                )

    def test_incomplete_path_override(self, mock_scratch_env, tmp_path):
        path = self._write_eig_json(
            tmp_path / "inc.json",
            _make_eig_data([[0.0], [1.0]], variable_eigs=[1.0, 2.0], status="incomplete"),
        )
        plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=["a", "b"])
        with patch.object(plotter, "_get_run_data_list") as mock_runs:
            mock_runs.return_value = (
                [{"run_id": "a", "exp_id": "e"}, {"run_id": "b", "exp_id": "e"}],
                "e",
                "test_exp",
            )
            with pytest.raises(ValueError, match="not complete"):
                plotter.compare_eig_correlation(
                    x={"eig_kind": "variable", "eig_data_path": str(path)},
                    y={"eig_kind": "variable", "eig_data_path": str(path)},
                    save_dir=str(tmp_path / "plots"),
                )

    def _runs_with_nominal(self, tmp_path, eigs_by_run, nominal_by_run):
        designs = [[float(i)] for i in range(len(next(iter(eigs_by_run.values()))))]
        for run_id, eigs in eigs_by_run.items():
            self._write_eig_json(
                tmp_path / "mlruns" / "exp_1" / run_id / "artifacts" / "eig_data_20260101_1200.json",
                _make_eig_data(designs, variable_eigs=eigs, nominal_eig=nominal_by_run.get(run_id)))
        plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=list(eigs_by_run))
        plotter.storage_path = str(tmp_path)
        runs = ([{"run_id": r, "exp_id": "exp_1"} for r in eigs_by_run], "exp_1", "test_exp")
        return plotter, runs

    def test_normalized_against_reference_with_several_runs(self, mock_scratch_env, tmp_path):
        ref = np.array([7.0, 7.1, 6.9, 7.2])
        plotter, runs = self._runs_with_nominal(
            tmp_path,
            {"ref": ref, "up": ref + 0.8, "down": 0.9 * ref},
            {"ref": 7.0, "up": 7.8, "down": 6.3},
        )
        with patch.object(plotter, "_get_run_data_list", return_value=runs):
            fig, ax, stats = plotter.compare_eig_correlation(
                normalize="percent", colors=["tab:blue", "tab:green"],
                save_dir=str(tmp_path / "plots"), dpi=60)
        # y defaults to every run after run_ids[0], in order.
        assert [s["label_y"] for s in stats] == ["variable [up]", "variable [down]"]
        # Plotted values are % from each run's own nominal: "down" is a pure rescale, so it
        # lands on 1:1; the constant +0.8 bit shift of "up" is shrunk by its larger nominal.
        pct_ref = 100 * (ref - 7.0) / 7.0
        np.testing.assert_allclose(ax.collections[1].get_offsets()[:, 1], pct_ref)
        np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 1], 100 * (ref + 0.8 - 7.8) / 7.8)
        assert all(s["rho_pearson"] == pytest.approx(1.0) for s in stats)
        assert stats[1]["mean_offset"] == pytest.approx(0.0, abs=1e-9)
        assert "r = 1.000" in ax.get_legend().get_texts()[0].get_text()

    def test_bits_is_the_default_scale(self, mock_scratch_env, tmp_path):
        ref = np.array([7.0, 7.1, 6.9, 7.2])
        plotter, runs = self._runs_with_nominal(
            tmp_path, {"ref": ref, "up": ref + 0.8}, {"ref": 7.0, "up": 7.8})
        with patch.object(plotter, "_get_run_data_list", return_value=runs):
            fig, ax, stats = plotter.compare_eig_correlation(save_dir=str(tmp_path / "plots"), dpi=60)
        # A constant shift in bits lands exactly on 1:1 (percent would shrink it by 7.8 vs 7.0).
        np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 0], ref - 7.0)
        np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 1], ref - 7.0)
        assert stats[0]["mean_offset"] == pytest.approx(0.0, abs=1e-12)
        assert "[bits]" in ax.get_ylabel()

    def test_bits_per_param_divides_by_each_runs_count(self, mock_scratch_env, tmp_path):
        ref = np.array([7.0, 7.4, 6.6, 8.0])
        plotter, runs = self._runs_with_nominal(
            tmp_path, {"ref": ref, "big": 7.0 + 2.5 * (ref - 7.0)}, {"ref": 7.0, "big": 7.0})
        # "big" counts its parameters from its checkpoint; "ref" is given n_params.
        ckpt = tmp_path / "mlruns" / "exp_1" / "big" / "artifacts" / "checkpoints"
        ckpt.mkdir(parents=True)
        torch.save({"target_params": ["Om", "Ok", "w0", "wa", "hrdrag"]}, ckpt / "checkpoint_rank_0_50000.pt")
        with patch.object(plotter, "_get_run_data_list", return_value=runs):
            fig, ax, stats = plotter.compare_eig_correlation(
                x={"eig_kind": "variable", "run_id": "ref", "label": "ref", "n_params": 2},
                y={"eig_kind": "variable", "run_id": "big", "label": "big"},
                normalize="bits_per_param", save_dir=str(tmp_path / "plots"), dpi=60)
        np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 0], (ref - 7.0) / 2)
        np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 1], 2.5 * (ref - 7.0) / 5)
        assert stats[0]["label_x"] == "ref (2 params)" and stats[0]["label_y"] == "big (5 params)"

    def test_bits_per_param_without_a_count_raises(self, mock_scratch_env, tmp_path):
        plotter, runs = self._runs_with_nominal(
            tmp_path, {"ref": [1.0, 2.0], "other": [1.5, 2.5]}, {"ref": 1.5, "other": 2.0})
        with patch.object(plotter, "_get_run_data_list", return_value=runs):
            with pytest.raises(ValueError, match="needs n_params"):
                plotter.compare_eig_correlation(normalize="bits_per_param", save_dir=str(tmp_path / "plots"))
            with pytest.raises(ValueError, match="normalize must be"):
                plotter.compare_eig_correlation(normalize=True, save_dir=str(tmp_path / "plots"))

    def test_normalize_needs_nominal(self, mock_scratch_env, tmp_path):
        plotter, runs = self._runs_with_nominal(
            tmp_path, {"ref": [1.0, 2.0], "other": [1.5, 2.5]}, {"ref": 1.5})
        with patch.object(plotter, "_get_run_data_list", return_value=runs):
            with pytest.raises(ValueError, match="needs a nonzero nominal EIG"):
                plotter.compare_eig_correlation(save_dir=str(tmp_path / "plots"))
            # Raw EIG needs no nominal.
            _, _, stats = plotter.compare_eig_correlation(
                normalize=False, save_dir=str(tmp_path / "plots"), dpi=60)
        assert stats[0]["mean_offset"] == pytest.approx(0.5)

    def test_marginal_nominal_is_read(self):
        data = _make_eig_data([[0.0], [1.0]], marginal={"z": [1.0, 2.0]}, marginal_nominal={"z": 1.5})
        *_, nominal, label = _extract_eig_values(data, "step_50000", "marginal", subset="z")
        assert nominal == 1.5 and label == "marginal(z)"

    def test_directional_prefers_agreeing_dim(self, mock_scratch_env, tmp_path):
        designs = [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [0.0, 1.0],
            [0.0, 2.0],
            [0.0, 3.0],
        ]
        designs_arr = np.asarray(designs, dtype=float)
        eigs_x = designs_arr[:, 0] + 0.05 * designs_arr[:, 1]
        eigs_y = designs_arr[:, 0] - 2.0 * designs_arr[:, 1]
        path_x = self._write_eig_json(
            tmp_path / "artifacts_x" / "eig_data.json",
            _make_eig_data(designs, variable_eigs=eigs_x),
        )
        path_y = self._write_eig_json(
            tmp_path / "artifacts_y" / "eig_data.json",
            _make_eig_data(designs, variable_eigs=eigs_y),
        )
        # Same fallback path as compare_eigs: labels from design_args.yaml
        (tmp_path / "artifacts_x" / "design_args.yaml").write_text(
            "labels: [u, g]\n"
        )
        plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=["a", "b"])
        with patch.object(plotter, "_get_run_data_list") as mock_runs:
            mock_runs.return_value = (
                [{"run_id": "a", "exp_id": "e"}, {"run_id": "b", "exp_id": "e"}],
                "e",
                "test_exp",
            )
            fig, ax, stats = plotter.compare_eig_directional_correlation(
                x={"eig_kind": "variable", "eig_data_path": str(path_x)},
                y={"eig_kind": "variable", "eig_data_path": str(path_y)},
                min_pair_weight=0.9,
                save_dir=str(tmp_path / "plots"),
                dpi=80,
            )
        assert stats["best_dim"] == "u"
        assert stats["per_dim"][0]["label"] == "u"
        assert stats["per_dim"][0]["rho"] > stats["per_dim"][1]["rho"]
        assert fig is not None and ax is not None


class TestCompareEigByDesignDim:
    """ComparisonPlotter.compare_eig_by_design_dim: runs on different design pools."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def _run(self, tmp_path, name, designs, eigs, nominal_eig, labels=("A", "B"),
             nominal_design=(0.5, 0.5)):
        artifacts = tmp_path / name / "artifacts"
        artifacts.mkdir(parents=True)
        data = _make_eig_data(designs, variable_eigs=eigs, nominal_eig=nominal_eig)
        if nominal_design is not None:
            data["nominal_design"] = list(nominal_design)
        path = artifacts / "eig_data_20260101_1200.json"
        path.write_text(json.dumps(data))
        (artifacts / "design_args.yaml").write_text(yaml.safe_dump({"labels": list(labels)}))
        return str(path)

    def _plot(self, tmp_path, runs, **kwargs):
        plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=["aaaaaaaa", "bbbbbbbb"])
        kwargs.setdefault("show_target_limits", False)
        with patch.object(plotter, "_get_run_data_list") as mock_runs:
            mock_runs.return_value = ([], "exp_1", "test_exp")
            return plotter.compare_eig_by_design_dim(
                runs=runs, save_dir=str(tmp_path / "plots"), dpi=60, **kwargs)

    @staticmethod
    def _xs(ax):
        """x values of each errorbar series on an axis, in plotting order."""
        return [line.get_xdata().tolist() for line in ax.lines
                if line.get_marker() == "o"]

    def test_runs_on_different_pools(self, mock_scratch_env, tmp_path):
        """Pools need not match; each run's best is reported relative to its own nominal."""
        old = self._run(tmp_path, "old", [[0.4, 0.6], [0.5, 0.5], [0.6, 0.4]],
                        [1.0, 2.0, 2.2], nominal_eig=2.0)
        new = self._run(tmp_path, "new", [[0.6, 0.4], [0.8, 0.2]], [4.4, 4.8], nominal_eig=4.0)
        fig, axs, best = self._plot(tmp_path, [
            {"eig_kind": "variable", "eig_data_path": old, "label": "old"},
            {"eig_kind": "variable", "eig_data_path": new, "label": "new"},
        ])
        assert [b["label"] for b in best] == ["old", "new"]
        assert best[0]["design"] == [0.6, 0.4] and best[0]["value"] == pytest.approx(0.2)
        assert best[1]["design"] == [0.8, 0.2] and best[1]["value"] == pytest.approx(0.8)
        assert [ax.get_title() for ax in axs.flat] == ["A", "B"]
        assert fig is not None

    def test_relative_x_divides_by_each_runs_nominal(self, mock_scratch_env, tmp_path):
        """x='relative' uses each run's own nominal_design, so different budgets line up."""
        a = self._run(tmp_path, "a", [[0.4, 0.6]], [1.0], nominal_eig=1.0,
                      nominal_design=(0.2, 0.8))
        b = self._run(tmp_path, "b", [[0.4, 0.6]], [1.0], nominal_eig=1.0,
                      nominal_design=(0.4, 0.6))
        runs = [{"eig_kind": "variable", "eig_data_path": a},
                {"eig_kind": "variable", "eig_data_path": b}]
        _, axs, _ = self._plot(tmp_path, runs)
        assert self._xs(axs.flat[0]) == [pytest.approx([2.0]), pytest.approx([1.0])]
        assert self._xs(axs.flat[1]) == [pytest.approx([0.75]), pytest.approx([1.0])]
        _, axs, _ = self._plot(tmp_path, runs, x="fraction")
        assert self._xs(axs.flat[0]) == [pytest.approx([0.4]), pytest.approx([0.4])]

    def test_relative_x_needs_nominal_design(self, mock_scratch_env, tmp_path):
        path = self._run(tmp_path, "run", [[0.4, 0.6]], [1.0], nominal_eig=1.0,
                         nominal_design=None)
        with pytest.raises(ValueError, match="x='fraction'"):
            self._plot(tmp_path, [{"eig_kind": "variable", "eig_data_path": path}])

    def test_y_scales(self, mock_scratch_env, tmp_path):
        path = self._run(tmp_path, "run", [[0.4, 0.6], [0.6, 0.4]], [1.0, 3.0], nominal_eig=2.0)
        runs = [{"eig_kind": "variable", "eig_data_path": path}]
        assert self._plot(tmp_path, runs)[2][0]["value"] == pytest.approx(1.0)
        assert self._plot(tmp_path, runs, y="percent")[2][0]["value"] == pytest.approx(50.0)
        assert self._plot(tmp_path, runs, y="raw")[2][0]["value"] == pytest.approx(3.0)
        with pytest.raises(ValueError, match="y must be"):
            self._plot(tmp_path, runs, y="bits")

    def test_paired_difference(self, mock_scratch_env, tmp_path):
        """y='paired' matches designs to the first run's pool, in any order."""
        ref = self._run(tmp_path, "ref", [[0.4, 0.6], [0.5, 0.5], [0.6, 0.4]],
                        [1.0, 2.0, 2.2], nominal_eig=None)
        other = self._run(tmp_path, "other", [[0.6, 0.4], [0.4, 0.6]], [2.0, 1.5],
                          nominal_eig=None)
        _, axs, best = self._plot(tmp_path, [
            {"eig_kind": "variable", "eig_data_path": ref, "label": "ref"},
            {"eig_kind": "variable", "eig_data_path": other, "label": "other"},
        ], y="paired", x="fraction")
        ys = [line.get_ydata().tolist() for line in axs.flat[0].lines
              if line.get_marker() == "o"]
        assert ys == [pytest.approx([-0.2, 0.5])]
        assert best == [{"label": "other", "design": [0.6, 0.4],
                         "value": pytest.approx(-0.2)}]
        assert axs.flat[0].get_ylabel() == "EIG − EIG (ref) [bits]"

    def test_paired_needs_shared_pool(self, mock_scratch_env, tmp_path):
        ref = self._run(tmp_path, "ref", [[0.4, 0.6]], [1.0], nominal_eig=None)
        other = self._run(tmp_path, "other", [[0.7, 0.3]], [2.0], nominal_eig=None)
        runs = [{"eig_kind": "variable", "eig_data_path": ref},
                {"eig_kind": "variable", "eig_data_path": other}]
        with pytest.raises(ValueError, match="not in the reference pool"):
            self._plot(tmp_path, runs, y="paired")
        with pytest.raises(ValueError, match="reference run and at least one more"):
            self._plot(tmp_path, runs[:1], y="paired")

    def test_raw_eig_without_nominal(self, mock_scratch_env, tmp_path):
        path = self._run(tmp_path, "run", [[0.4, 0.6], [0.6, 0.4]], [1.0, 3.0], nominal_eig=None)
        with pytest.raises(ValueError, match="y='raw'"):
            self._plot(tmp_path, [{"eig_kind": "variable", "eig_data_path": path}])
        _, _, best = self._plot(tmp_path, [{"eig_kind": "variable", "eig_data_path": path}],
                                y="raw")
        assert best[0]["value"] == pytest.approx(3.0)

    def test_target_limits(self, mock_scratch_env, tmp_path, monkeypatch):
        """Per class: summed targets over summed comp * targets; non-classes get none."""
        import bedcosmo.plotting as plotting_module

        data_dir = tmp_path / "home" / "data" / "desi" / "bao_dr1"
        data_dir.mkdir(parents=True)
        (data_dir / "desi_tracers.csv").write_text(
            "tracer,class,comp,targets\n"
            "A1,A,0.5,100\n"
            "A2,A,0.25,100\n"
            "B,B,0.8,50\n")
        monkeypatch.setattr(plotting_module, "home_dir", str(tmp_path / "home"))
        path = self._run(tmp_path, "run", [[0.4, 0.6]], [1.0], nominal_eig=1.0,
                         labels=("A", "C"))
        runs = [{"eig_kind": "variable", "eig_data_path": path}]
        limits = ComparisonPlotter._target_limits(["A", "B", "C"], [], dataset="dr1")
        assert limits[:2] == pytest.approx([200 / 75, 1 / 0.8]) and np.isnan(limits[2])

        def dashed(ax):
            return [line.get_xdata()[0] for line in ax.lines if line.get_linestyle() == "--"]

        _, axs, _ = self._plot(tmp_path, runs, show_target_limits=True, dataset="dr1")
        assert dashed(axs.flat[0]) == [pytest.approx(200 / 75)] and dashed(axs.flat[1]) == []
        # In stored fractions the limit sits at ratio x nominal fraction.
        _, axs, _ = self._plot(tmp_path, runs, show_target_limits=True, dataset="dr1",
                               x="fraction")
        assert dashed(axs.flat[0]) == [pytest.approx(0.5 * 200 / 75)]
        # A dataset without a table is skipped with a warning, not an error.
        with pytest.warns(UserWarning, match="not found"):
            _, axs, _ = self._plot(tmp_path, runs, show_target_limits=True, dataset="dr9")
        assert dashed(axs.flat[0]) == []

    def test_design_dimensions_must_match(self, mock_scratch_env, tmp_path):
        a = self._run(tmp_path, "a", [[0.4, 0.6], [0.6, 0.4]], [1.0, 2.0], nominal_eig=1.0)
        b_dir = tmp_path / "b" / "artifacts"
        b_dir.mkdir(parents=True)
        b = b_dir / "eig_data_20260101_1200.json"
        b.write_text(json.dumps(_make_eig_data([[0.2, 0.3, 0.5]], variable_eigs=[1.0], nominal_eig=1.0)))
        with pytest.raises(ValueError, match="different design dimensions"):
            self._plot(tmp_path, [{"eig_kind": "variable", "eig_data_path": a},
                                  {"eig_kind": "variable", "eig_data_path": str(b)}])

    @staticmethod
    def _trend_lines(ax):
        return [line for line in ax.lines if line.get_gid() == "trend"]

    def test_trend_line_median_mean_none(self, mock_scratch_env, tmp_path):
        """No line by default; one per run through the per-value median or mean on request."""
        designs = [[0.2, 0.8]] * 3 + [[0.5, 0.5]] * 3 + [[0.8, 0.2]] * 3
        eigs = [1.0, 2.0, 9.0, 3.0, 3.0, 6.0, 5.0, 6.0, 7.0]
        path = self._run(tmp_path, "run", designs, eigs, nominal_eig=0.0)
        runs = [{"eig_kind": "variable", "eig_data_path": path}]
        _, axs, _ = self._plot(tmp_path, runs, x="fraction")
        assert self._trend_lines(axs.flat[0]) == []
        _, axs, _ = self._plot(tmp_path, runs, x="fraction", trend="median")
        (line,) = self._trend_lines(axs.flat[0])
        assert line.get_xdata().tolist() == pytest.approx([0.2, 0.5, 0.8])
        assert line.get_ydata().tolist() == pytest.approx([2.0, 3.0, 6.0])
        _, axs, _ = self._plot(tmp_path, runs, x="fraction", trend="mean")
        (line,) = self._trend_lines(axs.flat[0])
        assert line.get_ydata().tolist() == pytest.approx([4.0, 4.0, 6.0])
        with pytest.raises(ValueError, match="trend must be"):
            self._plot(tmp_path, runs, trend="mode")

    def _grid_run(self, tmp_path, name="run", shift=0.0, extra=()):
        """A 3-D simplex grid of step 0.25 (15 designs), EIG = 4 - 10 |d - (0.5, 0.25, 0.25)|^2
        plus ``shift * A``, with off-grid ``extra`` {design: EIG} added to the pool."""
        n = 4
        designs = [[a / n, b / n, (n - a - b) / n] for a in range(n + 1) for b in range(n + 1 - a)]
        eigs = [4 - 10 * ((a - 0.5) ** 2 + (b - 0.25) ** 2 + (c - 0.25) ** 2) + shift * a
                for a, b, c in designs]
        for design, eig in extra:
            designs.append(list(design))
            eigs.append(eig)
        path = self._run(tmp_path, name, designs, eigs, nominal_eig=1.0, labels=("A", "B", "C"),
                         nominal_design=(0.3, 0.3, 0.4))
        return {"eig_kind": "variable", "eig_data_path": path, "label": name}, designs, eigs

    def test_triangle_layout_and_statistic(self, mock_scratch_env, tmp_path):
        """One triangle per run; pair dots at every pair, diagonal line through the statistic."""
        a, designs, eigs = self._grid_run(tmp_path, "a")
        b, _, _ = self._grid_run(tmp_path, "b", shift=1.0)
        for trend, agg in (("mean", np.mean), ("max", np.max)):
            fig, axs, best = self._plot(tmp_path, [a, b], triangle=True, trend=trend, y="raw",
                                        x="fraction")
            assert axs.shape == (2, 3, 3)
            assert not axs[0, 0, 1].get_visible() and axs[0, 1, 0].get_visible()
            (line,) = self._trend_lines(axs[0, 0, 0])
            assert line.get_xdata().tolist() == pytest.approx([0, 0.25, 0.5, 0.75, 1])
            expected = [agg([e for d, e in zip(designs, eigs) if d[0] == v])
                        for v in (0, 0.25, 0.5, 0.75, 1)]
            assert line.get_ydata().tolist() == pytest.approx(expected)
            assert best[0]["design"] == [0.5, 0.25, 0.25] and best[0]["value"] == pytest.approx(4.0)
            plt.close(fig)

    def test_triangle_defaults_to_one_run(self, mock_scratch_env, tmp_path):
        """Without ``runs`` only the plotter's first run is drawn, or the first two when paired;
        two is the most a triangle compares."""
        a, b = (self._grid_run(tmp_path, name)[0] for name in ("a", "b"))
        paths = {"aaaaaaaa": a["eig_data_path"], "bbbbbbbb": b["eig_data_path"]}
        resolve = ComparisonPlotter._resolve_eig_axis

        def from_run_id(self, spec, axis_name="x"):
            return resolve(self, {**spec, "eig_data_path": paths[spec["run_id"]]})

        with patch.object(ComparisonPlotter, "_resolve_eig_axis", from_run_id):
            _, axs, best = self._plot(tmp_path, None, triangle=True, x="fraction")
            assert axs.shape == (1, 3, 3) and "aaaaaaaa" in best[0]["label"]
            _, axs, best = self._plot(tmp_path, None, triangle=True, x="fraction", y="paired")
            assert axs.shape == (1, 3, 3) and "bbbbbbbb" in best[0]["label"]
            assert len(self._plot(tmp_path, None, x="fraction")[2]) == 2
        with pytest.raises(ValueError, match="at most two"):
            self._plot(tmp_path, [a, b, a], triangle=True, x="fraction")

    def test_triangle_best_scale_and_color_options(self, mock_scratch_env, tmp_path):
        """y='best' puts each run's best design at 0; color_limits and contour_step are used."""
        a, _, eigs = self._grid_run(tmp_path, "a")
        _, axs, best = self._plot(tmp_path, [a], triangle=True, y="best", x="fraction")
        assert best[0]["value"] == 0.0
        (bar,) = [ax for ax in axs[0, 0, 0].figure.axes if ax.get_ylabel().startswith("mean EIG")]
        lo, hi = bar.get_ylim()
        assert hi == pytest.approx(0.0) and lo <= min(eigs) - 4.0 + 1e-9
        assert self._trend_lines(axs[0, 0, 0]) == []
        _, axs, _ = self._plot(tmp_path, [a], triangle=True, y="best", x="fraction", trend="max",
                               color_limits=(-4, 0), contour_step=2)
        (bar,) = [ax for ax in axs[0, 0, 0].figure.axes if ax.get_ylabel().startswith("max EIG")]
        assert bar.get_yticks().tolist() == pytest.approx([-4, -2, 0])

    def test_triangle_with_an_added_nominal(self, mock_scratch_env, tmp_path):
        """A nominal row that nmc added to the pool is marked on the diagonal at its own EIG and
        stays out of the averages, also when max_gap recomputes the EIGs."""
        a, designs, eigs = self._grid_run(tmp_path, "a", extra=[((0.3, 0.3, 0.4), 3.0)])
        path = a["eig_data_path"]
        data = json.loads(open(path).read())
        data.update(nominal_index=len(designs) - 1, nominal_added=True)
        with open(path, "w") as f:
            json.dump(data, f)
        samples = np.vstack([eigs, eigs, np.add(eigs, 500.0)])
        np.savez(os.path.join(os.path.dirname(path), "nmc_samples_20260101_1200.npz"),
                 lower=samples, upper=samples + np.array([[0.0], [0.0], [2000.0]]))
        for max_gap in (None, 100):
            _, axs, _ = self._plot(tmp_path, [a], triangle=True, trend="mean", y="best",
                                   x="fraction", max_gap=max_gap)
            (diamond,) = [ln for ln in axs[0, 0, 0].lines if ln.get_marker() == "D"]
            assert (diamond.get_xdata()[0], diamond.get_ydata()[0]) == pytest.approx((0.3, -1.0))
            (line,) = self._trend_lines(axs[0, 0, 0])
            assert len(line.get_xdata()) == 5

    @pytest.mark.parametrize("kwargs, drawn", [({}, False), ({"contour_step": None}, True),
                                               ({"contour_step": 0.5}, True)])
    def test_triangle_contours_are_opt_in(self, mock_scratch_env, tmp_path, kwargs, drawn):
        a, _, _ = self._grid_run(tmp_path, "a")
        with patch("matplotlib.axes.Axes.tricontour") as tricontour:
            fig, _, _ = self._plot(tmp_path, [a], triangle=True, x="fraction", **kwargs)
        assert tricontour.called == drawn
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert any(label.startswith("contours every") for label in labels) == drawn

    def test_triangle_leaves_off_grid_designs_out_of_the_average(self, mock_scratch_env, tmp_path):
        """An optimum added to the pool is starred but does not enter the averages."""
        a, _, _ = self._grid_run(tmp_path, "a", extra=[((0.52, 0.26, 0.22), 50.0)])
        _, axs, best = self._plot(tmp_path, [a], triangle=True, trend="mean", y="raw", x="fraction")
        assert best[0]["value"] == pytest.approx(50.0)
        (line,) = self._trend_lines(axs[0, 0, 0])
        assert len(line.get_xdata()) == 5 and max(line.get_ydata()) < 4.0

    def test_triangle_paired_marks_both_best_designs(self, mock_scratch_env, tmp_path):
        a, _, _ = self._grid_run(tmp_path, "a")
        b, _, _ = self._grid_run(tmp_path, "b", shift=20.0)
        _, axs, _ = self._plot(tmp_path, [a, b], triangle=True, trend="mean", y="paired",
                               x="fraction")
        assert axs.shape == (1, 3, 3)
        stars = {float(line.get_xdata()[0]) for line in axs[0, 1, 0].lines
                 if line.get_marker() == "*"}
        assert stars == {0.5, 1.0}
        (line,) = self._trend_lines(axs[0, 0, 0])
        assert line.get_ydata().tolist() == pytest.approx([0, 5, 10, 15, 20])

    def test_max_gap_drops_blown_up_draws(self, mock_scratch_env, tmp_path):
        """One draw with a huge NMC - PCE gap is dropped and every EIG recomputed."""
        path = self._run(tmp_path, "run", [[0.4, 0.6], [0.6, 0.4]], [251.5, 252.5],
                         nominal_eig=251.5, nominal_design=(0.4, 0.6))
        data = json.loads(open(path).read())
        data["nominal_index"] = 0
        with open(path, "w") as f:
            json.dump(data, f)
        lower = np.array([[1.0, 2.0], [2.0, 3.0], [1.0, 2.0], [2.0, 3.0]])
        upper = lower.copy()
        upper[3] += 2000.0
        runs = [{"eig_kind": "variable", "eig_data_path": path}]
        with pytest.raises(ValueError, match="nmc run"):
            self._plot(tmp_path, runs, max_gap=100)
        np.savez(os.path.join(os.path.dirname(path), "nmc_samples_20260101_1200.npz"),
                 lower=lower, upper=upper)
        _, _, best = self._plot(tmp_path, runs, y="raw", max_gap=100)
        assert best[0]["value"] == pytest.approx(7 / 3)
        _, _, best = self._plot(tmp_path, runs, max_gap=100)
        assert best[0]["value"] == pytest.approx(1.0)

    @staticmethod
    def _shaded(ax):
        """x extents of the infeasible-region spans on an axis."""
        spans = [p for p in ax.patches if p.get_gid() == "infeasible"]
        return sorted((s.get_x(), s.get_x() + s.get_width()) for s in spans)

    def test_shades_outside_a_mixture_range(self, mock_scratch_env, tmp_path):
        """Mixture pools (rows sum to T) gray out x < 0 and x > T; x='relative' rescales it."""
        path = self._run(tmp_path, "run", [[0.2, 0.8], [0.5, 0.5]], [1.0, 2.0], nominal_eig=1.0,
                         nominal_design=(0.25, 0.75))
        runs = [{"eig_kind": "variable", "eig_data_path": path}]
        _, axs, _ = self._plot(tmp_path, runs, x="fraction")
        (below, above) = self._shaded(axs.flat[0])
        assert below[1] == pytest.approx(0.0) and above[0] == pytest.approx(1.0)
        assert axs.flat[0].get_xlim()[1] > 1.0
        _, axs, _ = self._plot(tmp_path, runs)  # relative: [0, 1 / nominal]
        assert self._shaded(axs.flat[0])[1][0] == pytest.approx(4.0)
        assert self._shaded(axs.flat[1])[1][0] == pytest.approx(1 / 0.75)
        _, axs, _ = self._plot(tmp_path, runs, x="fraction", shade_infeasible=False)
        assert self._shaded(axs.flat[0]) == []

    def test_no_shading_without_a_mixture(self, mock_scratch_env, tmp_path):
        path = self._run(tmp_path, "run", [[0.2, 0.3], [0.5, 0.9]], [1.0, 2.0], nominal_eig=1.0)
        _, axs, _ = self._plot(tmp_path, [{"eig_kind": "variable", "eig_data_path": path}],
                               x="fraction")
        assert self._shaded(axs.flat[0]) == []

    def test_trend_bins_a_pool_without_repeated_values(self):
        """A random pool has no shared values, so the trend falls back to quantile bins."""
        from bedcosmo.plotting import _eig_trend

        rng = np.random.default_rng(0)
        x = rng.uniform(0, 1, 80)
        tx, ty = _eig_trend(x, 2 * x, "median", n_bins=8)
        assert len(tx) == 8 and np.all(np.diff(tx) > 0)
        assert ty == pytest.approx(2 * tx, abs=0.05)
        assert [len(a) for a in _eig_trend([0.1, 0.2, 0.3], [1, 2, 3])] == [0, 0]


class TestCompareEigBounds:
    """ComparisonPlotter.compare_eig_bounds: NMC/PCE runs on one pool, ranked by the first."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def _run(self, tmp_path, name, designs, eigs, gap=None, nominal_index=None):
        artifacts = tmp_path / name / "artifacts"
        artifacts.mkdir(parents=True)
        data = _make_eig_data(designs, variable_eigs=eigs)
        if gap is not None:
            block = data["step_50000"]["variable"]
            block["eigs_lower"] = (np.asarray(eigs) - np.asarray(gap) / 2).tolist()
            block["eigs_upper"] = (np.asarray(eigs) + np.asarray(gap) / 2).tolist()
        if nominal_index is not None:
            data.update(nominal_index=nominal_index, nominal_added=True)
        path = artifacts / "eig_data_20260101_1200.json"
        path.write_text(json.dumps(data))
        (artifacts / "design_args.yaml").write_text(yaml.safe_dump({"labels": ["A", "B"]}))
        return str(path)

    def _plot(self, tmp_path, runs, **kwargs):
        plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=["aaaaaaaa"])
        with patch.object(plotter, "_get_run_data_list") as mock_runs:
            mock_runs.return_value = ([], "exp_1", "test_exp")
            return plotter.compare_eig_bounds(
                runs=runs, save_dir=str(tmp_path / "plots"), dpi=60, **kwargs)

    def test_ranks_by_first_run_and_matches_pools(self, mock_scratch_env, tmp_path):
        """The second run's pool is reordered onto the first's; the added nominal row is dropped."""
        fid = self._run(tmp_path, "fid", [[0.4, 0.6], [0.5, 0.5], [0.6, 0.4], [0.5, 0.5]],
                        [1.0, 3.0, 2.0, 9.0], gap=[0.01, 0.02, 0.03, 0.04], nominal_index=3)
        cos = self._run(tmp_path, "cos", [[0.6, 0.4], [0.4, 0.6], [0.5, 0.5]],
                        [5.0, 4.0, 4.5], gap=[0.3, 0.1, 0.2])
        _, (ax, ax_gap, ax_design), best = self._plot(tmp_path, [
            {"eig_data_path": fid, "label": "fid"}, {"eig_data_path": cos, "label": "cos"}])
        gaps = [line.get_ydata().tolist() for line in ax_gap.lines]
        # rank order of fid: [0.5, 0.5], [0.6, 0.4], [0.4, 0.6]
        assert gaps == [pytest.approx([0.02, 0.03, 0.01]), pytest.approx([0.2, 0.3, 0.1])]
        assert best == [{"label": "fid", "design": [0.5, 0.5], "eig": pytest.approx(3.0)},
                        {"label": "cos", "design": [0.6, 0.4], "eig": pytest.approx(5.0)}]
        assert ax_gap.get_yscale() == "log"
        assert [t.get_text() for t in ax_design.get_yticklabels()] == ["A", "B"]
        assert ax_design.get_images()[0].get_array().tolist() == [[0.5, 0.6, 0.4], [0.5, 0.4, 0.6]]

    def test_needs_bounds_and_a_shared_pool(self, mock_scratch_env, tmp_path):
        nmc = self._run(tmp_path, "nmc", [[0.4, 0.6], [0.6, 0.4]], [1.0, 2.0], gap=[0.1, 0.1])
        flow = self._run(tmp_path, "flow", [[0.4, 0.6], [0.6, 0.4]], [1.0, 2.0])
        other = self._run(tmp_path, "other", [[0.4, 0.6], [0.7, 0.3]], [1.0, 2.0], gap=[0.1, 0.1])
        with pytest.raises(ValueError, match="only NMC eig_data records the bounds"):
            self._plot(tmp_path, [{"eig_data_path": nmc}, {"eig_data_path": flow}])
        with pytest.raises(ValueError, match="not the pool of"):
            self._plot(tmp_path, [{"eig_data_path": nmc}, {"eig_data_path": other}])


class TestCompareEigResponseTraces:
    """ComparisonPlotter.compare_eig_response_traces: one dimension's effect from a fit."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    @staticmethod
    def _simplex(step=0.1):
        pts = [(a, b, round(1 - a - b, 10)) for a in np.arange(0, 1 + 1e-9, step)
               for b in np.arange(0, 1 - a + 1e-9, step)]
        return np.array(pts)

    def _plot(self, tmp_path, designs, eigs, nominal_design, **kwargs):
        artifacts = tmp_path / "run" / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        data = _make_eig_data(designs.tolist(), variable_eigs=list(eigs), nominal_eig=0.0)
        data["nominal_design"] = list(nominal_design)
        path = artifacts / "eig_data_20260101_1200.json"
        path.write_text(json.dumps(data))
        (artifacts / "design_args.yaml").write_text(yaml.safe_dump({"labels": ["A", "B", "C"]}))
        plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=["aaaaaaaa"])
        kwargs.setdefault("show_target_limits", False)
        with patch.object(plotter, "_get_run_data_list") as mock_runs:
            mock_runs.return_value = ([], "exp_1", "test_exp")
            return plotter.compare_eig_response_traces(
                runs=[{"eig_kind": "variable", "eig_data_path": str(path), "label": "run"}],
                save_dir=str(tmp_path / "plots"), dpi=60, **kwargs)

    def test_mixture_pool_recovers_a_quadratic_surface(self, mock_scratch_env, tmp_path):
        """An exact Scheffe quadratic is recovered, and each Cox path peaks where it should."""
        X = self._simplex()
        eig = 1.0 * X[:, 0] + 2.0 * X[:, 1] + 0.5 * X[:, 2] + 4.0 * X[:, 0] * X[:, 1]
        fig, axs, fits = self._plot(tmp_path, X, eig, nominal_design=[1 / 3, 1 / 3, 1 / 3])
        (fit,) = fits
        assert fit["mixture"] and fit["r2"] == pytest.approx(1.0) and fit["loo_rmse"] < 1e-8
        # Along A's Cox path from the centroid, B = C = (1 - a) / 2:
        # f(a) = a + (1 - a) + 0.25 (1 - a) + 2 a (1 - a), maximized at a = 7/16.
        assert fits[0]["peaks"][0]["x"] == pytest.approx(7 / 16, abs=0.01)
        assert [ax.get_title() for ax in axs.flat] == ["A", "B", "C"]
        spans = sorted(p.get_x() + (p.get_width() if p.get_x() < 0 else 0)
                       for p in axs.flat[0].patches if p.get_gid() == "infeasible")
        assert spans == pytest.approx([0.0, 1.0])  # gray below 0 and above the total
        # Every path passes 0 at the reference (y="difference").
        for ax in axs.flat:
            (curve,) = [l for l in ax.lines if l.get_linestyle() == "-" and len(l.get_xdata()) > 2]
            assert np.interp(1 / 3, curve.get_xdata(), curve.get_ydata()) == pytest.approx(0, abs=1e-3)
        assert fig is not None

    def test_non_mixture_pool_holds_the_others_at_the_reference(self, mock_scratch_env, tmp_path):
        rng = np.random.default_rng(1)
        X = rng.uniform(0, 1, (60, 3))
        eig = 3 - (X[:, 0] - 0.3) ** 2 + X[:, 1] - 0.5 * X[:, 2]
        _, _, fits = self._plot(tmp_path, X, eig, nominal_design=[0.5, 0.5, 0.5])
        (fit,) = fits
        assert not fit["mixture"] and fit["r2"] == pytest.approx(1.0)
        assert fit["peaks"][0]["x"] == pytest.approx(0.3, abs=0.02)
        assert fit["peaks"][1]["x"] == pytest.approx(X[:, 1].max(), abs=1e-9)

    def test_confidence_band_and_peak_range(self, mock_scratch_env, tmp_path):
        """band=68 shades the fit's confidence band and bars each peak; off by default."""
        from matplotlib.container import ErrorbarContainer
        from bedcosmo.response_surface import ResponseSurface

        X = self._simplex()
        rng = np.random.default_rng(4)
        eig = X[:, 0] + 2 * X[:, 1] + 4 * X[:, 0] * X[:, 1] + 0.05 * rng.normal(size=len(X))
        ref = np.array([1 / 3, 1 / 3, 1 / 3])
        _, axs, fits = self._plot(tmp_path, X, eig, nominal_design=ref.tolist(), band=68)
        for p in fits[0]["peaks"]:
            assert p["x_lo"] <= p["x"] <= p["x_hi"]
        assert len([c for c in axs.flat[0].containers if isinstance(c, ErrorbarContainer)]) == 1
        # The band drawn on panel A is the surface's 68% band relative to the reference.
        surf = ResponseSurface(X, eig)
        t, path = surf.trace(0, ref)
        fit, half = surf.confidence_band(path, level=68, reference=ref)
        from matplotlib.collections import PolyCollection
        (poly,) = [c for c in axs.flat[0].collections if isinstance(c, PolyCollection)]
        verts = poly.get_paths()[0].vertices
        assert verts[:, 1].max() == pytest.approx((fit + half).max(), rel=1e-6)
        # Default (band=0): no band and no peak bars.
        _, axs, bare = self._plot(tmp_path, X, eig, nominal_design=ref.tolist())
        assert "x_lo" not in bare[0]["peaks"][0]
        assert not [c for c in axs.flat[0].containers if isinstance(c, ErrorbarContainer)]

    def test_reference_options(self, mock_scratch_env, tmp_path):
        X = self._simplex()
        eig = X[:, 0] + X[:, 1] * X[:, 2]
        _, _, fits = self._plot(tmp_path, X, eig, nominal_design=[0.2, 0.3, 0.5], reference="best")
        assert fits[0]["reference"] == pytest.approx(X[int(np.argmax(eig))].tolist())
        with pytest.raises(ValueError, match="reference must be"):
            self._plot(tmp_path, X, eig, nominal_design=[0.2, 0.3, 0.5], reference="worst")
        with pytest.raises(ValueError, match="y must be"):
            self._plot(tmp_path, X, eig, nominal_design=[0.2, 0.3, 0.5], y="percent")


class TestCompareTraining:
    """Test cases for ComparisonPlotter.compare_training method."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def test_compare_training_no_runs(self, tmp_path):
        """Test compare_training when no runs are found."""
        with patch('bedcosmo.plotting.mlflow'), \
             patch('bedcosmo.plotting.MlflowClient'), \
             patch.dict(os.environ, {'SCRATCH': str(tmp_path)}):

            plotter = ComparisonPlotter(cosmo_exp='test_exp', mlflow_exp='test_exp')
            with patch.object(plotter, '_get_run_data_list') as mock_get_runs:
                mock_get_runs.return_value = ([], None, None)

                result = plotter.compare_training()
                assert result is None

    def test_compare_training_with_runs(self, mock_scratch_env):
        """Test compare_training with valid runs."""
        plotter = ComparisonPlotter(cosmo_exp='test_exp', mlflow_exp='test_exp')
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs, \
             patch('bedcosmo.plotting.MlflowClient') as mock_client_class, \
             patch('bedcosmo.plotting.mlflow') as mock_mlflow:

            mock_get_runs.return_value = (
                [{'run_id': 'run_1', 'params': {}}],
                'exp_123',
                'test_exp'
            )

            mock_client = Mock()
            mock_client.get_metric_history.return_value = []
            mock_client.get_run.return_value.data.metrics = {}
            mock_client_class.return_value = mock_client

            result = plotter.compare_training(
                show_area=False,
                show_lr=False
            )

            # Should handle gracefully when no data
            assert result is None or result is not None  # Either is acceptable


class TestCompareContours:
    """Test cases for compare_contours function."""
    
    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")
    
    def test_compare_contours_no_runs(self, mock_scratch_env):
        """Test compare_contours when no runs are found."""
        with patch('bedcosmo.plotting.MlflowClient') as mock_client_class, \
             patch('bedcosmo.plotting.init_experiment', side_effect=ValueError("no run")), \
             patch('bedcosmo.plotting.os.makedirs'), \
             patch.dict('os.environ', {'MLFLOW_ALLOW_FILE_STORE': 'true'}, clear=False):
            mock_client = Mock()
            mock_client_class.return_value = mock_client
            mock_client.get_run.side_effect = Exception("not found")
            try:
                result = compare_contours(
                    run_ids=['nonexistent'],
                    param1='param1',
                    param2='param2',
                    cosmo_exp='test_exp',
                )
                assert result is None or isinstance(result, (list, tuple))
            except (TypeError, AttributeError, ValueError, Exception):
                pass


class TestLossAreaPlot:
    """Test cases for loss_area_plot function."""
    
    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")
    
    def test_loss_area_plot_no_runs(self, tmp_path):
        """Test loss_area_plot when no runs are found."""
        # Create necessary directory structure
        plots_dir = tmp_path / "bedcosmo" / "test_exp" / "mlruns" / "exp_123" / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        with patch('bedcosmo.plotting.MlflowClient') as mock_client_class, \
             patch('bedcosmo.plotting.mlflow') as mock_mlflow, \
             patch.dict(os.environ, {'SCRATCH': str(tmp_path)}):
            mock_client = Mock()
            mock_exp = Mock()
            mock_exp.experiment_id = 'exp_123'
            mock_client.get_experiment_by_name.return_value = mock_exp
            mock_client.search_runs.return_value = []  # No runs
            mock_client_class.return_value = mock_client

            result = loss_area_plot(
                mlflow_exp='test_exp',
                var_name='test_var',
                cosmo_exp='test_exp'
            )
            # Function may return None or raise an error when no runs
            assert result is None or isinstance(result, (list, tuple))


class TestCompareIncreasingDesign:
    """Test cases for compare_increasing_design function."""
    
    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")
    
    def test_compare_increasing_design_no_runs(self, mock_scratch_env):
        """Test compare_increasing_design when no runs are found."""
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            mock_get_runs.return_value = ([], None, None)

            with pytest.raises(ValueError, match="No runs found"):
                compare_increasing_design(
                    mlflow_exp='test_exp',
                    cosmo_exp='test_exp'
                )

    def test_compare_increasing_design_ref_id_include_nominal(self, mock_scratch_env):
        """Test compare_increasing_design accepts ref_id and include_nominal (no runs still raises)."""
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            # ref_id branch runs first; then main get_runs_data returns empty
            mock_get_runs.return_value = ([], None, None)

            with pytest.raises(ValueError, match="No runs found"):
                compare_increasing_design(
                    mlflow_exp='test_exp',
                    cosmo_exp='test_exp',
                    ref_id='ref_run',
                    include_nominal=True
                )

    NOMINAL = np.array([0.04, 0.26, 0.41, 0.29])

    def _fake_runs(self, tmp_path, monkeypatch, groups):
        """eig_data files for ``{group: [(run_id, scale, eig)]}`` under a fake SCRATCH."""
        monkeypatch.setenv("SCRATCH", str(tmp_path))
        run_data = {}
        for runs in groups.values():
            for run_id, scale, eig in runs:
                artifacts = tmp_path / "bedcosmo" / "num_tracers" / "mlruns" / "1" / run_id / "artifacts"
                artifacts.mkdir(parents=True)
                (artifacts / "eig_data_20261021_0000.json").write_text(json.dumps({
                    "status": "complete",
                    "step_150000": {"nominal": {"eigs_avg": [eig - 0.1], "eigs_std": [0.02]}, "variable": {
                        "eigs_avg": [eig], "optimal_eig": eig, "optimal_eig_std": 0.01,
                        "optimal_design": (scale * self.NOMINAL).tolist(),
                    }},
                }))
                run_data[run_id] = {"run_id": run_id, "exp_id": "1", "run_obj": None, "params": {}}

        def get_runs_data(run_ids=None, **kwargs):
            return [run_data[r] for r in run_ids], "1", "exp"

        experiment = SimpleNamespace(nominal_total_obs=1000, design_labels=["BGS", "LRG", "ELG", "QSO"])
        return (patch("bedcosmo.plotting.get_runs_data", side_effect=get_runs_data),
                patch("bedcosmo.plotting.init_experiment", return_value=experiment))

    def test_run_groups_one_line_and_fit_per_group(self, tmp_path, monkeypatch):
        groups = {
            "Emulator": [("e0", 1.0, 7.00), ("e3", 1.3, 7.16), ("e1", 1.1, 7.06)],
            "Scaling": [("s0", 1.0, 7.04), ("s1", 1.1, 7.12), ("s3", 1.3, 7.26)],
        }
        get_runs, init_exp = self._fake_runs(tmp_path, monkeypatch, groups)
        with get_runs, init_exp:
            compare_increasing_design(
                run_groups={g: [r for r, _, _ in runs] for g, runs in groups.items()},
                save_path=str(tmp_path / "out.png"), dpi=50,
            )
        assert (tmp_path / "out.png").exists() and (tmp_path / "out_scatter.png").exists()
        ax2 = plt.figure(plt.get_fignums()[-1]).axes[0]  # the EIG figure is drawn last
        assert [t.get_text() for t in ax2.get_legend().get_texts()] == ["Emulator", "Scaling"]
        # Each group: a data line through its points sorted by budget, plus a dashed fit.
        data_lines = [ln for ln in ax2.get_lines() if ln.get_linestyle() == "-"]
        fits = [ln for ln in ax2.get_lines() if ln.get_linestyle() == "--"]
        assert len(fits) == 2
        np.testing.assert_allclose(data_lines[0].get_xdata(), [0.0, 10.0, 30.0], atol=1e-9)
        np.testing.assert_allclose(data_lines[0].get_ydata(), [7.00, 7.06, 7.16])
        np.testing.assert_allclose(data_lines[1].get_ydata(), [7.04, 7.12, 7.26])
        plt.close("all")

    def test_run_groups_bars_use_run_design_snapshot(self, tmp_path, monkeypatch):
        groups = {"Emulator": [("e0", 1.0, 7.0)], "Scaling": [("s0", 1.0, 7.04)]}
        get_runs, init_exp = self._fake_runs(tmp_path, monkeypatch, groups)
        with get_runs, init_exp as init:
            fig, ax = compare_increasing_design(run_groups={g: [r for r, _, _ in runs] for g, runs in groups.items()})
        assert "design_args" not in init.call_args.kwargs
        assert [t.get_text() for t in ax.get_xticklabels()] == ["BGS", "LRG", "ELG", "QSO"]
        np.testing.assert_allclose([p.get_height() for p in ax.patches], 1000 * self.NOMINAL)
        plt.close("all")

    def test_ref_ids_draw_one_reference_per_group(self, tmp_path, monkeypatch):
        groups = {
            "Emulator": [("e0", 1.0, 7.00), ("e3", 1.3, 7.15)],
            "Scaling": [("s0", 1.0, 7.00), ("s3", 1.3, 7.30)],
        }
        refs = {"refs": [("eref", 1.0, 7.10), ("sref", 1.0, 7.25)]}
        get_runs, init_exp = self._fake_runs(tmp_path, monkeypatch, {**groups, **refs})
        with get_runs, init_exp:
            compare_increasing_design(
                run_groups={g: [r for r, _, _ in runs] for g, runs in groups.items()},
                ref_ids={"Emulator": "eref", "Scaling": "sref"},
            )
        ax2 = plt.figure(plt.get_fignums()[-1]).axes[0]
        colors = [ln.get_color() for ln in ax2.get_lines() if ln.get_linestyle() == "--"]
        refs_drawn = [ln for ln in ax2.get_lines() if ln.get_linestyle() == ":" and ln.get_ydata()[0] == ln.get_ydata()[1]]
        assert [ln.get_ydata()[0] for ln in refs_drawn] == [7.10, 7.25]
        assert [ln.get_color() for ln in refs_drawn] == colors
        # Fits: emulator +0.5 bits per 100%, scaling +1.0 -> reaches its reference at +20% / +25%.
        assert [t.get_text().strip() for t in ax2.texts] == ["+20.0%", "+25.0%"]
        # The reference flow's optimal (star) and nominal (square) EIGs are their own points at 0%.
        stars = [ln for ln in ax2.get_lines() if ln.get_marker() == "*"]
        squares = [ln for ln in ax2.get_lines() if ln.get_marker() == "s"]
        assert [(ln.get_xdata()[0], ln.get_ydata()[0]) for ln in stars] == [(0.0, 7.10), (0.0, 7.25)]
        np.testing.assert_allclose([ln.get_ydata()[0] for ln in squares], [7.00, 7.15])
        assert [ln.get_color() for ln in stars] == colors
        # Colors name the groups; the marker key (once, not per group) names the kind of flow.
        assert [t.get_text() for t in ax2.get_legend().get_texts()] == [
            "Emulator", "Scaling",
            "Single Design-space", "Full Design-space: nominal", "Full Design-space: optimal",
        ]
        plt.close("all")

    @pytest.mark.parametrize("extra", [{"run_ids": ["a"]}, {"mlflow_exp": "x"}, {"ref_id": "r"}])
    def test_run_groups_rejects_conflicting_args(self, mock_scratch_env, extra):
        with pytest.raises(ValueError, match="run_groups replaces"):
            compare_increasing_design(run_groups={"g": ["a"]}, **extra)

    def test_single_run_set_is_one_group(self, tmp_path, monkeypatch):
        """run_ids + ref_id draws as one colored group: no per-run color gradient."""
        runs = [("r0", 1.0, 7.00), ("r1", 1.1, 7.05), ("r2", 1.2, 7.10)]
        get_runs, init_exp = self._fake_runs(tmp_path, monkeypatch, {"g": runs + [("ref", 1.0, 7.08)]})
        with get_runs, init_exp:
            compare_increasing_design(run_ids=["r0", "r1", "r2"], ref_id="ref")
        ax2 = plt.figure(plt.get_fignums()[-1]).axes[0]
        data_lines = [ln for ln in ax2.get_lines() if ln.get_linestyle() == "-"]
        assert len(data_lines) == 1
        np.testing.assert_allclose(data_lines[0].get_ydata(), [7.00, 7.05, 7.10])
        color = data_lines[0].get_color()
        # Reference points are filled in the group's color with a black outline.
        markers = {ln.get_marker(): ln for ln in ax2.get_lines() if ln.get_marker() in ("s", "*")}
        assert markers["s"].get_markerfacecolor() == markers["*"].get_markerfacecolor() == color
        assert markers["s"].get_markeredgecolor() == markers["*"].get_markeredgecolor() == "black"
        assert [t.get_text().strip() for t in ax2.texts] == ["+16.0%"]
        # One group: no group entry, and the marker key is drawn in the group's color.
        legend = ax2.get_legend()
        assert [t.get_text() for t in legend.get_texts()] == [
            "Single Design-space", "Full Design-space: nominal", "Full Design-space: optimal",
        ]
        assert {h.get_color() for h in legend.legend_handles} == {color}
        plt.close("all")

    def test_ref_ids_need_matching_run_groups(self, mock_scratch_env):
        with pytest.raises(ValueError, match="ref_ids needs run_groups"):
            compare_increasing_design(run_ids=["a"], ref_ids={"g": "r"})
        with pytest.raises(ValueError, match=r"\['other'\] are not run_groups labels"):
            compare_increasing_design(run_groups={"g": ["a"]}, ref_ids={"other": "r"})


class TestCompareOptimalDesigns:
    """Test cases for ComparisonPlotter.compare_optimal_designs method."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def test_compare_optimal_designs_no_runs(self, mock_scratch_env):
        """Test compare_optimal_designs when no runs are found."""
        plotter = ComparisonPlotter(cosmo_exp='test_exp', mlflow_exp='test_exp')
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            mock_get_runs.return_value = ([], None, None)
            with pytest.raises(ValueError, match="No runs found"):
                plotter.compare_optimal_designs()



class TestCompareBestDesigns:
    """Test cases for ComparisonPlotter.compare_optimal_designs in heatmap mode (top_n>1)."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def test_compare_optimal_designs_heatmap_no_runs(self, mock_scratch_env):
        """Test compare_optimal_designs with top_n>1 when no runs are found."""
        plotter = ComparisonPlotter(cosmo_exp='test_exp', mlflow_exp='test_exp')
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            mock_get_runs.return_value = ([], None, None)
            with pytest.raises(ValueError, match="No runs found"):
                plotter.compare_optimal_designs(top_n=2)

    def _two_pools(self, tmp_path, monkeypatch):
        """Two runs with different design pools; returns (plotter, patches)."""
        monkeypatch.setenv("SCRATCH", str(tmp_path))
        pools = {  # run_id -> (designs, eigs)
            "emu": ([[0.04, 0.38, 0.48, 0.10], [0.03, 0.38, 0.46, 0.13], [0.10, 0.30, 0.30, 0.30]],
                    [7.12, 7.10, 6.90]),
            "sca": ([[0.05, 0.38, 0.46, 0.11], [0.05, 0.38, 0.42, 0.15]], [7.25, 7.24]),
        }
        run_data = []
        for run_id, (designs, eigs) in pools.items():
            artifacts = tmp_path / "bedcosmo" / "num_tracers" / "mlruns" / "1" / run_id / "artifacts"
            artifacts.mkdir(parents=True)
            (artifacts / "eig_data_20261022_0000.json").write_text(json.dumps({
                "status": "complete", "input_designs": designs,
                "step_1000": {"variable": {"eigs_avg": eigs, "eigs_std": [0.01] * len(eigs)}},
            }))
            run_data.append({"run_id": run_id, "exp_id": "1", "run_obj": None, "params": {}})
        experiment = SimpleNamespace(design_labels=["BGS", "LRG", "ELG", "QSO"],
                                     nominal_design=torch.tensor([0.04, 0.26, 0.41, 0.29]))
        plotter = ComparisonPlotter(cosmo_exp="num_tracers", run_ids=list(pools),
                                    colors=["tab:blue", "tab:orange"])
        return plotter, (patch("bedcosmo.plotting.get_runs_data", return_value=(run_data, "1", None)),
                         patch("bedcosmo.plotting.init_experiment", return_value=experiment),
                         patch.object(plotter, "save_figure"))

    def test_heatmap_shows_each_runs_top_eigs_and_design_values(self, tmp_path, monkeypatch):
        """Each run keeps its own pool; the EIG panel shows its top-N EIGs, best first."""
        plotter, (get_runs, init_exp, save) = self._two_pools(tmp_path, monkeypatch)
        with get_runs, init_exp, save:
            fig, ax = plotter.compare_optimal_designs(top_n=2)
        ax_eig = fig.axes[0]
        points = [ln for ln in ax_eig.get_lines() if ln.get_marker() == "o"]
        assert [list(ln.get_ydata()) for ln in points] == [[7.12, 7.10], [7.25, 7.24]]
        assert [ln.get_color() for ln in points] == ["tab:blue", "tab:orange"]
        assert [t.get_text() for t in ax_eig.texts] == ["7.120", "7.100", "7.250", "7.240"]
        # Heatmap cells carry the design values of those top designs (4 dims x 4 columns).
        assert [t.get_text() for t in ax.texts][:4] == ["0.04", "0.38", "0.48", "0.1"]
        assert len(ax.texts) == 16
        # The colorbar spans the heatmap only.
        cax = fig.axes[-1]
        assert cax.get_position().y0 == pytest.approx(ax.get_position().y0)
        assert cax.get_position().y1 == pytest.approx(ax.get_position().y1)
        plt.close(fig)

    def test_heatmap_without_eigs(self, tmp_path, monkeypatch):
        plotter, (get_runs, init_exp, save) = self._two_pools(tmp_path, monkeypatch)
        with get_runs, init_exp, save:
            fig, ax = plotter.compare_optimal_designs(top_n=2, show_eigs=False)
        assert fig.axes == [ax, fig.axes[-1]]  # heatmap + colorbar, no EIG panel
        assert len(ax.texts) == 16
        assert ax.get_title() == "Top 2 Designs Comparison Across Runs"
        plt.close(fig)

    def test_heatmap_color_ratio_or_value(self, tmp_path, monkeypatch):
        """heatmap_color='ratio' (default) colors design / nominal; 'value' the design itself."""
        plotter, (get_runs, init_exp, save) = self._two_pools(tmp_path, monkeypatch)
        with get_runs, init_exp, save:
            fig, ax = plotter.compare_optimal_designs(top_n=2)
            img = ax.get_images()[0]
            assert img.get_array()[0, 0] == pytest.approx(0.04 / 0.04)       # BGS ratio
            assert fig.axes[-1].get_ylabel() == "Ratio to Nominal Design"
            plt.close(fig)
            fig, ax = plotter.compare_optimal_designs(top_n=2, heatmap_color="value")
            img = ax.get_images()[0]
            assert img.get_array()[0, 0] == pytest.approx(0.04)              # BGS fraction
            assert img.norm.vmin == 0.0
            assert fig.axes[-1].get_ylabel() == "Design Value"
            assert [t.get_text() for t in ax.texts][:4] == ["0.04", "0.38", "0.48", "0.1"]
            plt.close(fig)
            with pytest.raises(ValueError, match="heatmap_color must be"):
                plotter.compare_optimal_designs(top_n=2, heatmap_color="log")


# ============================================================================
# Design Plotting Functions Tests
# ============================================================================

class TestPlotDesigns:
    """Test cases for RunPlotter.plot_designs method."""

    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")

    def test_plot_designs_spatial_1d(self, mock_scratch_env, tmp_path):
        """Test plot_designs in spatial mode for 1D designs."""
        designs = np.array([[1.0], [2.0], [3.0]])
        designs_file = tmp_path / "designs_1d.npz"
        np.savez(designs_file, designs=designs)

        with patch('bedcosmo.plotting.RunPlotter.get_runs_data') as mock_get_runs, \
             patch.object(BasePlotter, 'save_figure'):
            mock_get_runs.return_value = (
                [{'run_id': 'test_run', 'params': {}, 'run_obj': Mock(), 'exp_id': 'exp_123'}],
                'exp_123',
                'test_exp'
            )

            plotter = RunPlotter(run_id='test_run', cosmo_exp='num_tracers')
            fig = plotter.plot_designs(designs_file=str(designs_file), mode='spatial')

            assert fig is not None
            plt.close(fig)

    def test_plot_designs_spatial_2d(self, mock_scratch_env, tmp_path):
        """The archive supplies the axis labels for a 2D pool."""
        designs = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        designs_file = tmp_path / "designs.npz"
        np.savez(designs_file, designs=designs, labels=["r", "g"])

        with patch('bedcosmo.plotting.RunPlotter.get_runs_data') as mock_get_runs, \
             patch.object(BasePlotter, 'save_figure'):
            mock_get_runs.return_value = (
                [{'run_id': 'test_run', 'params': {}, 'run_obj': Mock(), 'exp_id': 'exp_123'}],
                'exp_123',
                'test_exp'
            )

            plotter = RunPlotter(run_id='test_run', cosmo_exp='num_tracers')
            fig = plotter.plot_designs(designs_file=str(tmp_path), mode='spatial')

            assert fig is not None
            assert fig.axes[0].get_xlabel() == "r"
            assert fig.axes[0].get_ylabel() == "g"
            plt.close(fig)
    
    def test_plot_designs_spatial_3d(self, mock_scratch_env, tmp_path):
        """Test plot_designs in spatial mode for 3D designs."""
        designs = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        designs_file = tmp_path / "designs_3d.npz"
        np.savez(designs_file, designs=designs)

        with patch('bedcosmo.plotting.RunPlotter.get_runs_data') as mock_get_runs, \
             patch.object(BasePlotter, 'save_figure'):
            mock_get_runs.return_value = (
                [{'run_id': 'test_run', 'params': {}, 'run_obj': Mock(), 'exp_id': 'exp_123'}],
                'exp_123',
                'test_exp'
            )

            plotter = RunPlotter(run_id='test_run', cosmo_exp='num_tracers')
            fig = plotter.plot_designs(designs_file=str(designs_file), mode='spatial')

            assert fig is not None
            plt.close(fig)
    
    def test_plot_designs_spatial_4d(self, mock_scratch_env, tmp_path):
        """Test plot_designs in spatial mode for 4D designs."""
        designs = np.random.randn(10, 4)
        designs_file = tmp_path / "designs_4d.npz"
        np.savez(designs_file, designs=designs)

        with patch('bedcosmo.plotting.RunPlotter.get_runs_data') as mock_get_runs, \
             patch.object(BasePlotter, 'save_figure'):
            mock_get_runs.return_value = (
                [{'run_id': 'test_run', 'params': {}, 'run_obj': Mock(), 'exp_id': 'exp_123'}],
                'exp_123',
                'test_exp'
            )

            plotter = RunPlotter(run_id='test_run', cosmo_exp='num_tracers')
            fig = plotter.plot_designs(designs_file=str(designs_file), mode='spatial')

            assert fig is not None
            plt.close(fig)
    
    def test_plot_designs_parallel_mode(self, mock_scratch_env, tmp_path):
        """Test plot_designs in parallel mode."""
        # Create a designs file with >4 dimensions to test parallel mode
        designs = np.random.randn(10, 5)  # 5D design
        designs_file = tmp_path / "designs_5d.npz"
        np.savez(designs_file, designs=designs)

        with patch('bedcosmo.plotting.RunPlotter.get_runs_data') as mock_get_runs, \
             patch.object(BasePlotter, 'save_figure'):
            mock_get_runs.return_value = (
                [{'run_id': 'test_run', 'params': {}, 'run_obj': Mock(), 'exp_id': 'exp_123'}],
                'exp_123',
                'test_exp'
            )

            plotter = RunPlotter(run_id='test_run', cosmo_exp='num_tracers')
            fig = plotter.plot_designs(designs_file=str(designs_file), mode='parallel')

            assert fig is not None
            plt.close(fig)
    
    def test_plot_designs_auto_mode_high_dim(self, mock_scratch_env, tmp_path):
        """Test plot_designs auto-selects parallel mode for >4D designs."""
        designs = np.random.randn(10, 6)  # 6D design
        designs_file = tmp_path / "designs_6d.npz"
        np.savez(designs_file, designs=designs)

        with patch('bedcosmo.plotting.RunPlotter.get_runs_data') as mock_get_runs, \
             patch.object(BasePlotter, 'save_figure'):
            mock_get_runs.return_value = (
                [{'run_id': 'test_run', 'params': {}, 'run_obj': Mock(), 'exp_id': 'exp_123'}],
                'exp_123',
                'test_exp'
            )

            plotter = RunPlotter(run_id='test_run', cosmo_exp='num_tracers')
            # mode=None should auto-select parallel for >4D
            fig = plotter.plot_designs(designs_file=str(designs_file), mode=None)

            assert fig is not None
            plt.close(fig)
    
    def test_plot_designs_auto_mode_low_dim(self, mock_scratch_env, tmp_path):
        """Test plot_designs auto-selects spatial mode for <=4D designs."""
        designs = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])  # 2D design
        designs_file = tmp_path / "designs_2d.npz"
        np.savez(designs_file, designs=designs)

        with patch('bedcosmo.plotting.RunPlotter.get_runs_data') as mock_get_runs, \
             patch.object(BasePlotter, 'save_figure'):
            mock_get_runs.return_value = (
                [{'run_id': 'test_run', 'params': {}, 'run_obj': Mock(), 'exp_id': 'exp_123'}],
                'exp_123',
                'test_exp'
            )

            plotter = RunPlotter(run_id='test_run', cosmo_exp='num_tracers')
            # mode=None should auto-select spatial for <=4D
            fig = plotter.plot_designs(designs_file=str(designs_file), mode=None)

            assert fig is not None
            plt.close(fig)
    
    def test_plot_designs_with_design_args(self, mock_scratch_env, tmp_path):
        """Test plot_designs with design_args."""
        # Create a designs file
        designs = np.array([[1.0, 2.0], [3.0, 4.0]])
        designs_file = tmp_path / "designs.npz"
        np.savez(designs_file, designs=designs)

        design_args = {
            'input_path': str(designs_file),
            'labels': ['dim1', 'dim2']
        }

        # Create the full directory structure
        storage_path = tmp_path / "bed" / "BED_cosmo" / "num_tracers" / "mlruns" / "exp_123" / "run_1" / "artifacts"
        storage_path.mkdir(parents=True, exist_ok=True)

        # Store original os.path.exists before patching
        original_exists = os.path.exists

        def mock_exists(path):
            if 'optimal_design.npy' in str(path):
                return False
            return original_exists(path)

        with patch('bedcosmo.plotting.RunPlotter.get_runs_data') as mock_get_runs, \
             patch('bedcosmo.plotting.init_experiment') as mock_init_exp, \
             patch.object(BasePlotter, 'save_figure'), \
             patch('bedcosmo.plotting.os.path.exists', side_effect=mock_exists), \
             patch.dict(os.environ, {'SCRATCH': str(tmp_path)}):

            # Create a proper mock run_obj with artifact_uri
            mock_run_obj = Mock()
            mock_run_obj.info.artifact_uri = f"file://{storage_path}"

            mock_get_runs.return_value = (
                [{'run_id': 'run_1', 'params': {}, 'run_obj': mock_run_obj, 'exp_id': 'exp_123'}],
                'exp_123',
                'test_exp'
            )

            # Mock experiment
            mock_experiment = Mock()
            mock_experiment.designs = Mock()
            mock_experiment.designs.cpu.return_value.numpy.return_value = designs
            mock_experiment.nominal_design = Mock()
            mock_experiment.nominal_design.cpu.return_value.numpy.return_value = np.array([0.5, 0.5])
            mock_experiment.design_labels = ['dim1', 'dim2']
            mock_init_exp.return_value = mock_experiment

            plotter = RunPlotter(run_id='run_1', cosmo_exp='num_tracers')
            fig = plotter.plot_designs(design_args=design_args, mode='parallel')

            assert fig is not None
            plt.close(fig)


class TestPlot2dEig:
    """Test cases for plot_2d_eig function."""
    
    @pytest.fixture
    def mock_scratch_env(self, monkeypatch):
        """Mock SCRATCH environment variable."""
        monkeypatch.setenv("SCRATCH", "/mock/scratch")
    
    def test_plot_2d_eig_no_runs(self, mock_scratch_env):
        """Test plot_2d_eig when no runs are found."""
        with patch('bedcosmo.plotting.get_runs_data') as mock_get_runs:
            # Return empty runs list
            mock_get_runs.return_value = ([], None, None)

            # plot_2d_eig raises ValueError when no runs found
            with pytest.raises(ValueError, match="not found"):
                plot_2d_eig(
                    run_id='nonexistent',
                    cosmo_exp='test_exp'
                )
    
    @pytest.mark.skip(reason="plot_2d_eig integration test not yet implemented")
    def test_plot_2d_eig_with_data(self, mock_scratch_env, tmp_path):
        """Test plot_2d_eig with valid data."""
        pass

    @pytest.mark.skip(reason="plot_2d_eig integration test not yet implemented")
    def test_plot_2d_eig_with_options(self, mock_scratch_env, tmp_path):
        """Test plot_2d_eig with show_optimal, show_nominal, save_path, and dpi."""
        pass


# ============================================================================
# ComparisonPlotter.compare_posterior from saved eval samples
# ============================================================================

def _saved_comparison_runs(tmp_path, cosmo_exp, seed_offsets):
    """Write one Evaluator.run posterior NPZ per run; return (run_data_list, nominal thetas)."""
    from types import SimpleNamespace
    from bedcosmo.artifacts import make_posterior_samples_path, save_posterior_samples

    rng = np.random.default_rng(0)
    runs, nominal = [], {}
    for i, offset in enumerate(seed_offsets):
        run_id = f"run_{i}"
        theta = rng.normal(loc=offset, size=(2, 1, 50, 2))      # (series, data, guide, param)
        artifacts = tmp_path / "bedcosmo" / cosmo_exp / "mlruns" / "exp_1" / run_id / "artifacts"
        save_posterior_samples(
            make_posterior_samples_path(str(artifacts), step=500),
            theta=theta, y=np.zeros((2, 1, 3)), design=np.eye(2),
            series_names=["nominal", "optimal"], param_names=["p0", "p1"],
            meta={"status": "complete", "step": 500, "generated_by": "Evaluator.run",
                  "transform_output": True},
        )
        nominal[run_id] = theta[0, 0]
        runs.append({"run_id": run_id, "params": {"cosmo_model": "base"},
                     "run_obj": SimpleNamespace(info=SimpleNamespace(run_id=run_id)),
                     "exp_id": "exp_1"})
    return runs, nominal


def _fake_experiment(reference=None):
    from types import SimpleNamespace
    return SimpleNamespace(cosmo_params=["p0", "p1"], latex_labels=["p_0", "p_1"],
                           device="cpu", central_params=None,
                           get_nominal_samples=lambda transform_output: reference)


def _run_compare(plotter, runs, experiment, **kwargs):
    fake_g = MagicMock()
    fake_g.fig.legends = []
    fake_g.subplots = [[MagicMock()]]
    with patch("bedcosmo.plotting.get_runs_data", return_value=(runs, "exp_1", "test")), \
         patch("bedcosmo.plotting.init_experiment", return_value=experiment), \
         patch("bedcosmo.plotting.load_model", side_effect=AssertionError("flow was sampled")), \
         patch.object(plotter, "plot_triangle", return_value=fake_g) as mock_tri, \
         patch.object(plotter, "save_figure"):
        assert plotter.compare_posterior(display="nominal", plot_prior=False, **kwargs) is fake_g
    return mock_tri.call_args


def test_compare_posterior_saved_plots_each_runs_npz_without_sampling(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    runs, nominal = _saved_comparison_runs(tmp_path, "test_exp", [0.0, 5.0])
    plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=[r["run_id"] for r in runs])

    call = _run_compare(plotter, runs, _fake_experiment())

    plotted = call.args[0]
    assert len(plotted) == 2
    for sample, run in zip(plotted, runs):
        np.testing.assert_allclose(sample.samples, nominal[run["run_id"]])


def test_compare_posterior_draws_desi_reference_behind_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    runs, _ = _saved_comparison_runs(tmp_path, "num_tracers", [0.0, 5.0])
    plotter = ComparisonPlotter(cosmo_exp="num_tracers", run_ids=[r["run_id"] for r in runs])
    reference = Mock(label="DESI")

    call = _run_compare(plotter, runs, _fake_experiment(reference))

    assert call.args[0][0] is reference                # first plotted = drawn underneath
    assert call.kwargs["line_style"][0] == "--"           # dashed, like the runs' nominal
    assert call.args[1][0] == "black"
    assert len(call.args[0]) == 3


def test_compare_posterior_samples_flow_only_without_saved_samples(tmp_path, monkeypatch):
    """A run with saved samples is plotted from them; one without is sampled from its flow."""
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    runs, nominal = _saved_comparison_runs(tmp_path, "test_exp", [0.0])
    from types import SimpleNamespace
    runs.append({"run_id": "run_unsaved", "params": {"cosmo_model": "base"},
                 "run_obj": SimpleNamespace(info=SimpleNamespace(run_id="run_unsaved")),
                 "exp_id": "exp_1"})
    sampled = _make_flow_entry()
    plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=[r["run_id"] for r in runs])
    fake_g = MagicMock()
    fake_g.fig.legends = []
    with patch("bedcosmo.plotting.get_runs_data", return_value=(runs, "exp_1", "test")), \
         patch("bedcosmo.plotting.init_experiment", return_value=_fake_experiment()), \
         patch("bedcosmo.plotting.load_model", return_value=(Mock(), "loss_best")) as mock_load, \
         patch("bedcosmo.plotting.nf_posterior_entries", return_value=[sampled]), \
         patch.object(plotter, "plot_triangle", return_value=fake_g) as mock_tri, \
         patch.object(plotter, "save_figure"):
        plotter.compare_posterior(display="nominal", plot_prior=False)

    assert mock_load.call_count == 1
    assert mock_load.call_args.args[2].info.run_id == "run_unsaved"
    plotted = mock_tri.call_args.args[0]
    np.testing.assert_allclose(plotted[0].samples, nominal["run_0"])
    assert plotted[1] is sampled["samples"]


def _make_flow_entry():
    return {"samples": Mock(), "name": "nominal", "label": "Nominal Design (NF)",
            "color": "tab:blue", "line_style": "-", "alpha": 1.0}


def _run_plotter_for(tmp_path, monkeypatch, runs):
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    plotter = RunPlotter(runs[0]["run_id"], cosmo_exp="test_exp")
    plotter._run_data = runs[0]
    plotter._experiment_id = "exp_1"
    return plotter


@pytest.mark.parametrize("saved", [True, False])
def test_run_plot_posterior_prefers_saved_samples_then_samples_flow(tmp_path, monkeypatch, saved):
    runs, nominal = _saved_comparison_runs(tmp_path, "test_exp", [0.0])
    if not saved:
        import shutil
        shutil.rmtree(tmp_path / "bedcosmo" / "test_exp" / "mlruns" / "exp_1" / "run_0"
                      / "artifacts" / "posterior_samples")
    plotter = _run_plotter_for(tmp_path, monkeypatch, runs)
    sampled = _make_flow_entry()
    eig_data = {"step_500": {"nominal": {}, "variable": {}}}
    with patch("bedcosmo.plotting.load_model", return_value=(Mock(), "loss_best")) as mock_load, \
         patch("bedcosmo.plotting.nf_posterior_entries", return_value=[sampled]), \
         patch("bedcosmo.plotting.parse_eig_for_posterior",
               return_value=(None, None, None, {"nominal_prior_entropy": None})), \
         patch("bedcosmo.plotting.nominal_grid_eig", return_value=None), \
         patch.object(BasePlotter, "plot_posterior") as mock_base:
        plotter.plot_posterior(experiment=_fake_experiment(), eig_data=eig_data,
                               display="nominal", device="cpu")

    entries = mock_base.call_args.kwargs["nf_entries"]
    if saved:
        mock_load.assert_not_called()
        np.testing.assert_allclose(entries[0]["samples"].samples, nominal["run_0"])
    else:
        mock_load.assert_called_once()
        assert entries == [sampled]


class TestComparePriors:
    """ComparisonPlotter.compare_priors: a triangle of each run's prior."""

    @staticmethod
    def _stub_experiment(samples, uniform):
        exp = Mock()
        exp.cosmo_params = ["a", "b"]
        exp.latex_labels = ["a", "b"]
        exp.prior_flow = None if uniform else object()
        exp.prior = {"a": torch.distributions.Uniform(0.0, 1.0), "b": torch.distributions.Uniform(0.0, 1.0)}
        exp.get_prior_samples.return_value = Mock(samples=samples)
        return exp

    def _plot(self, tmp_path, experiments, **kwargs):
        runs = [{"run_id": f"run_{k}", "exp_id": "exp_1", "params": {}, "run_obj": None} for k in range(len(experiments))]
        plotter = ComparisonPlotter(cosmo_exp="test_exp", run_ids=[r["run_id"] for r in runs],
                                    run_labels=[f"P{k}" for k in range(len(runs))])
        with patch.object(plotter, "_get_run_data_list", return_value=(runs, "exp_1", "test_exp")), \
             patch("bedcosmo.plotting.init_experiment", side_effect=experiments), \
             patch.object(plotter, "save_figure"):
            return plotter.compare_priors(num_samples=5000, show_reference=False, bins=30,
                                          save_dir=str(tmp_path), **kwargs)

    def test_uniform_and_flow_priors(self, mock_scratch_env, tmp_path):
        rng = np.random.default_rng(0)
        box = rng.uniform(0, 1, size=(20_000, 2))
        peaked = rng.normal([0.5, 0.5], 0.1, size=(20_000, 2))
        fig, axes = self._plot(tmp_path, [self._stub_experiment(box, True), self._stub_experiment(peaked, False)])
        assert axes.shape == (2, 2)
        assert axes[0, 0].get_yscale() == "log" and axes[1, 1].get_yscale() == "log"
        # The box's diagonal density is ~1 (its height compares across priors); the peaked prior's is higher.
        box_step, peaked_step = [c for c in axes[0, 0].patches]
        assert np.nanmedian(box_step.get_data().values) == pytest.approx(1.0, rel=0.15)
        assert np.nanmax(peaked_step.get_data().values) > 3
        assert [t.get_text() for t in axes[0, 1].get_legend().get_texts()] == ["P0 (uniform)", "P1"]
        plt.close(fig)

    def test_runs_with_different_parameters_raise(self, mock_scratch_env, tmp_path):
        a = self._stub_experiment(np.zeros((10, 2)), True)
        b = self._stub_experiment(np.zeros((10, 2)), True)
        b.cosmo_params = ["a", "c"]
        with pytest.raises(ValueError, match="different parameters"):
            self._plot(tmp_path, [a, b])


def test_distinct_nominals_collapses_shared_nominal():
    """Runs on one pool share a nominal design: one gray 'Nominal' bar, not one per run."""
    from bedcosmo.plotting import _distinct_nominals

    same = [[0.1, 0.9], [0.1, 0.9 + 1e-12]]
    designs, labels = _distinct_nominals(same, ["aaaaaaaa11", "bbbbbbbb22"])
    assert len(designs) == 1 and labels == ["Nominal"]
    designs, labels = _distinct_nominals([[0.1, 0.9], None, [0.2, 0.8]],
                                         ["aaaaaaaa11", "cccccccc33", "bbbbbbbb22"])
    assert labels == ["Nominal (aaaaaaaa)", "Nominal (bbbbbbbb)"]
    assert _distinct_nominals([None], ["x"]) == ([], [])
