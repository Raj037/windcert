"""Tests for scripts/eval_villa_checkpoint.py pure-Python GT evaluation and comparison logic."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_villa_checkpoint import (  # noqa: E402
    compare_arm_reports,
    extract_heldout_gt_pairs,
    summarize_pair_errors,
)


def test_extract_heldout_gt_pairs_converts_xyz_to_zyx_and_filters_z(tmp_path: Path) -> None:
    gt = {
        "collections": {
            "in_window": {
                "name": "chain_a",
                "points": {
                    "0": {"p": [100.0, 200.0, 15100.0], "wind_a": 1.0},
                    "1": {"p": [120.0, 200.0, 15100.0], "wind_a": 2.0},
                    "2": {"p": [140.0, 200.0, 15100.0], "wind_a": 4.0},
                    "3": {"p": [160.0, 200.0, 16200.0], "wind_a": 5.0},
                },
            },
            "out_of_window": {
                "name": "chain_b",
                "points": {
                    "0": {"p": [10.0, 20.0, 9000.0], "wind_a": 1.0},
                    "1": {"p": [30.0, 20.0, 9000.0], "wind_a": 2.0},
                },
            },
        }
    }
    gt_path = tmp_path / "relative_windings.json"
    gt_path.write_text(json.dumps(gt))

    pairs = extract_heldout_gt_pairs(gt_path, z_begin=15000.0, z_end=16000.0)
    # 3 in-window points -> 3 ordered pairs: (0,1) dw=1, (0,2) dw=3, (1,2) dw=2
    assert pairs.num_chains == 1
    assert pairs.pairs_zyx.shape == (3, 2, 3)
    np.testing.assert_allclose(pairs.dw_gt, [1.0, 3.0, 2.0])
    # Point 0 converted [x=100, y=200, z=15100] -> [15100, 200, 100]
    np.testing.assert_allclose(pairs.pairs_zyx[0, 0], [15100.0, 200.0, 100.0])


def test_summarize_pair_errors_and_compare_reports(tmp_path: Path) -> None:
    pred = np.array([1.05, 1.85, 3.40, 1.00], dtype=np.float64)
    gt = np.array([1.00, 2.00, 3.00, 1.00], dtype=np.float64)
    valid = np.array([True, True, True, False], dtype=bool)
    dw1_mask = np.isclose(gt, 1.0)

    s_dw1 = summarize_pair_errors(pred, gt, valid, dw1_mask)
    assert s_dw1["count"] == 2
    assert s_dw1["valid_count"] == 1
    assert abs(float(s_dw1["mae"]) - 0.05) < 1e-6
    assert abs(float(s_dw1["within_025"]) - 1.0) < 1e-6

    s_all = summarize_pair_errors(pred, gt, valid)
    assert s_all["valid_count"] == 3
    # abs errs = [0.05, 0.15, 0.40] -> mae=0.20, p50=0.15, within_025=2/3, within_050=1.0
    assert abs(float(s_all["mae"]) - 0.2) < 1e-6
    assert abs(float(s_all["p50"]) - 0.15) < 1e-6
    assert abs(float(s_all["within_025"]) - round(2.0 / 3.0, 4)) < 1e-6
    assert abs(float(s_all["within_050"]) - 1.0) < 1e-6

    rep_a = {
        "arm_name": "official_raw",
        "completed_iterations": 1000,
        "dr_per_winding_fitted": 22.0,
        "dw1": s_dw1,
        "dw2_10": summarize_pair_errors(pred, gt, valid, gt >= 1.5),
        "all_pairs": s_all,
        "metrics_history": [
            {"iteration": 200, "metrics": {"total_loss": 1.2}},
            {"iteration": 400, "metrics": {"total_loss": 0.6}},
        ],
    }
    rep_b = {
        "arm_name": "official_plus_windcert",
        "completed_iterations": 1000,
        "dr_per_winding_fitted": 21.8,
        "dw1": {**s_dw1, "mae": 0.02, "within_025": 1.0},
        "dw2_10": {**summarize_pair_errors(pred, gt, valid, gt >= 1.5), "mae": 0.08, "within_025": 1.0},
        "all_pairs": {**s_all, "mae": 0.06, "p95": 0.12},
        "metrics_history": [
            {"iteration": 200, "metrics": {"total_loss": 0.9}},
            {"iteration": 400, "metrics": {"total_loss": 0.3}},
        ],
    }

    out_json = tmp_path / "merged.json"
    out_fig = tmp_path / "compare.png"
    merged = compare_arm_reports([rep_a, rep_b], out_json=out_json, out_figure=out_fig)
    assert len(merged["arms"]) == 2
    assert out_json.is_file()
    assert out_fig.is_file()


def test_summarize_pair_errors_zero_valid_returns_unscored_none() -> None:
    pred = np.array([1.0, 2.0], dtype=np.float64)
    gt = np.array([1.0, 2.0], dtype=np.float64)
    valid = np.array([False, False], dtype=bool)
    res = summarize_pair_errors(pred, gt, valid)
    assert res["count"] == 2
    assert res["valid_count"] == 0
    assert res["valid_fraction"] == 0.0
    assert res["scored"] is False
    for k in ("mae", "rmse", "p50", "p95", "within_025", "within_050"):
        assert res[k] is None


def test_extract_heldout_gt_pairs_skips_nan_and_compare_handles_none_mae(tmp_path: Path) -> None:
    gt = {
        "collections": {
            "with_nan": {
                "name": "chain_nan",
                "points": {
                    "0": {"p": [100.0, 200.0, 15100.0], "wind_a": 1.0},
                    "1": {"p": [120.0, 200.0, 15100.0], "wind_a": float("nan")},
                    "2": {"p": [140.0, 200.0, 15100.0], "wind_a": 2.0},
                    "3": {"p": [float("nan"), 200.0, 15100.0], "wind_a": 3.0},
                },
            }
        }
    }
    gt_path = tmp_path / "relative_windings_nan.json"
    gt_path.write_text(json.dumps(gt))
    pairs = extract_heldout_gt_pairs(gt_path, z_begin=15000.0, z_end=16000.0)
    assert pairs.pairs_zyx.shape == (1, 2, 3)
    np.testing.assert_allclose(pairs.dw_gt, [1.0])

    unscored = summarize_pair_errors(
        np.array([1.0], dtype=np.float64),
        np.array([1.0], dtype=np.float64),
        np.array([False], dtype=bool),
    )
    rep = {
        "arm_name": "official_raw",
        "completed_iterations": 100,
        "dr_per_winding_fitted": 20.0,
        "dw1": unscored,
        "dw2_10": unscored,
        "all_pairs": unscored,
        "metrics_history": [],
    }
    out_json = tmp_path / "merged_none.json"
    out_fig = tmp_path / "compare_none.png"
    merged = compare_arm_reports([rep], out_json=out_json, out_figure=out_fig)
    assert merged["arms"][0]["dw1"]["scored"] is False
    assert out_fig.is_file()


def test_summarize_pair_errors_filters_nan_gt_dw() -> None:
    res = summarize_pair_errors(
        np.array([1.0, 2.0], dtype=np.float64),
        np.array([1.0, float("nan")], dtype=np.float64),
        np.array([True, True], dtype=bool),
    )
    assert res["scored"] is True
    assert res["valid_count"] == 1
    assert res["mae"] == 0.0
