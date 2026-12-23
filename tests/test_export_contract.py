"""Contract tests for winding_inference_crossings v1 and VC3D relative_windings.json."""

from __future__ import annotations

import json
import numpy as np
import pytest
from scipy.interpolate import interp1d

from windcert.export import (
    export_relative_windings_json,
    export_winding_inference_crossings,
    verify_winding_inference_store,
)
from windcert.holonomy import CertifiedSegment


def _sample_segments() -> list[CertifiedSegment]:
    segs = []
    for rid, angle in enumerate([0.0, np.pi / 4]):
        u = np.array([0.0, np.sin(angle), np.cos(angle)], dtype=np.float64)
        orig = np.array([50.0, 100.0, 100.0], dtype=np.float64) + 20.0 * u
        ts = np.array([10.0, 22.0, 34.0, 46.0], dtype=np.float64)
        pts = orig[None, :] + ts[:, None] * u[None, :]
        segs.append(
            CertifiedSegment(
                ray_id=rid,
                origin_zyx=orig,
                unit_dir_zyx=u,
                t_crossings=ts,
                pts_zyx=pts,
                step_support_zero=np.array([2, 2, 2], dtype=np.int32),
                step_support_conflict=np.array([0, 0, 0], dtype=np.int32),
                confidence=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            )
        )
    return segs


def test_export_and_verify_winding_inference_crossings(tmp_path) -> None:
    segs = _sample_segments()
    # 1) Default fit-level coordinate scale (1.0 -> |ray_step_zyx| == 1.0)
    store_dir_1x = tmp_path / "wic_store_1x"
    export_winding_inference_crossings(segs, store_dir_1x)
    z_to_umb_1x = interp1d([0.0, 1000.0], [[100.0, 100.0], [100.0, 100.0]], axis=0, fill_value="extrapolate")
    info_1x = verify_winding_inference_store(store_dir_1x, z_to_umbilicus_yx=z_to_umb_1x)
    assert info_1x["num_rays"] == 2
    assert info_1x["num_crossings"] == 8
    assert info_1x["num_inward_rays"] == 0
    step_arr = np.load(store_dir_1x / "shard_0000" / "ray_step_zyx.npy")
    np.testing.assert_allclose(np.linalg.norm(step_arr, axis=1), 1.0, atol=1e-5)

    # 2) Optional scaled export (e.g. 4.0)
    store_dir = tmp_path / "wic_store"
    export_winding_inference_crossings(segs, store_dir, coordinate_scale_to_base=4.0)

    z_to_umb = interp1d([0.0, 1000.0], [[400.0, 400.0], [400.0, 400.0]], axis=0, fill_value="extrapolate")
    info = verify_winding_inference_store(store_dir, z_to_umbilicus_yx=z_to_umb)
    assert info["num_rays"] == 2
    assert info["num_crossings"] == 8
    assert info["num_inward_rays"] == 0

    # Tampering with crossing_t must fail SHA-256 verification
    ct_path = store_dir / "shard_0000" / "crossing_t.npy"
    arr = np.load(ct_path).copy()
    arr[0] += 1.0
    np.save(ct_path, arr)
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_winding_inference_store(store_dir)


def test_export_relative_windings_json_schema(tmp_path) -> None:
    segs = _sample_segments()
    out_json = tmp_path / "relative_windings.json"
    export_relative_windings_json(segs, out_json, coordinate_scale=1.0)

    doc = json.loads(out_json.read_text())
    assert "collections" in doc
    assert len(doc["collections"]) == 2
    col1 = doc["collections"]["1"]
    assert col1["metadata"]["winding_is_absolute"] is False
    pts = list(col1["points"].values())
    assert len(pts) == 4
    assert [p["wind_a"] for p in pts] == [0.0, 1.0, 2.0, 3.0]
    # Verify XYZ order (first point x = 100 + 30*1 = 130, y = 100, z = 50)
    np.testing.assert_allclose(pts[0]["p"], [130.0, 100.0, 50.0], atol=1e-5)


def test_verify_store_rejects_nan_and_zero_length_steps(tmp_path) -> None:
    import hashlib
    from windcert.export import _canonical_digest

    segs = _sample_segments()
    z_to_umb = interp1d([0.0, 1000.0], [[100.0, 100.0], [100.0, 100.0]], axis=0, fill_value="extrapolate")

    def _tamper_and_resign(store_dir, fname: str, fn) -> None:
        arr_path = store_dir / "shard_0000" / fname
        arr = np.load(arr_path).copy()
        fn(arr)
        np.save(arr_path, arr)
        raw = arr_path.read_bytes()
        mpath = store_dir / "manifest.json"
        m = json.loads(mpath.read_text())
        key = fname.removesuffix(".npy")
        m["shards"][0]["arrays"][key]["sha256"] = hashlib.sha256(raw).hexdigest()
        m["shards"][0]["arrays"][key]["size_bytes"] = len(raw)
        m.pop("fingerprint", None)
        m["fingerprint"] = _canonical_digest(m)
        mpath.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")

    # 1) NaN ray origin must fail verification even with valid SHA-256 & manifest fingerprint
    s_nan = tmp_path / "wic_nan_origin"
    export_winding_inference_crossings(segs, s_nan)
    _tamper_and_resign(s_nan, "ray_origin_zyx.npy", lambda a: a.__setitem__((0, 0), np.nan))
    with pytest.raises(ValueError, match="non-finite"):
        verify_winding_inference_store(s_nan, z_to_umbilicus_yx=z_to_umb)

    # 2) Zero-length ray step must fail verification even with valid SHA-256 & manifest fingerprint
    s_zero = tmp_path / "wic_zero_step"
    export_winding_inference_crossings(segs, s_zero)
    _tamper_and_resign(s_zero, "ray_step_zyx.npy", lambda a: a.__setitem__(0, [0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="zero-length"):
        verify_winding_inference_store(s_zero, z_to_umbilicus_yx=z_to_umb)

    # 3) NaN umbilicus trend must NOT silently pass as outward (+1.0)
    s_nan_umb = tmp_path / "wic_nan_umb"
    export_winding_inference_crossings(segs, s_nan_umb)
    z_to_nan = lambda z: np.full((len(z), 2), np.nan, dtype=np.float64)
    with pytest.raises(ValueError, match="non-finite"):
        verify_winding_inference_store(s_nan_umb, z_to_umbilicus_yx=z_to_nan)


def test_certify_cli_rejects_overlapping_z_stride(tmp_path, monkeypatch) -> None:
    import sys
    from windcert import certify_store

    store_dir = tmp_path / "wic_ok"
    export_winding_inference_crossings(_sample_segments(), store_dir)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "certify_store",
            "certify",
            "--scroll",
            "PHercParis4",
            "--store",
            str(store_dir),
            "--z-min",
            "0",
            "--z-max",
            "100",
            "--z-chunk",
            "32",
            "--z-stride",
            "16",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(ValueError, match="z_stride must be 0 or >= z_chunk"):
        certify_store.main()


def test_print_summary_table_handles_unscored_none_metrics(capsys) -> None:
    from windcert.eval import print_summary_table

    summary = {
        "scroll": "PHercParis4",
        "split": "test",
        "chains_evaluated": 1,
        "chords_evaluated": 1,
        "total_wall_seconds": 0.1,
        "peak_rss_mb": 10.0,
        "export_verification": {"num_rays": 0, "num_crossings": 0, "num_inward_rays": 0},
        "modes": {
            "M3": {
                "emitted_segments": 0,
                "consecutive_dw1": {
                    "coverage": 0.0,
                    "exact_acc": None,
                    "skip_rate": None,
                    "scored": False,
                },
                "multi_wrap_dw2_10": {
                    "coverage": 0.0,
                    "exact_acc": None,
                    "skip_rate": None,
                    "mae": None,
                    "scored": False,
                },
                "segment_purity": {
                    "exact_segment_rate": None,
                    "scored": False,
                },
            }
        },
    }
    print_summary_table(summary)
    out = capsys.readouterr().out
    assert "N/A" in out


def test_score_mode_on_chords_catches_reversed_winding_sign() -> None:
    from windcert.eval import ChordSpec, score_mode_on_chords

    chord = ChordSpec(
        "1",
        "c1",
        np.array([[50.0, 100.0, 130.0], [50.0, 100.0, 140.0], [50.0, 100.0, 150.0]]),
        np.array([0.0, 1.0, 2.0]),
    )
    rev_pts = np.array([[50.0, 100.0, 150.0], [50.0, 100.0, 140.0], [50.0, 100.0, 130.0]])
    rev_seg = CertifiedSegment(
        ray_id=0,
        origin_zyx=rev_pts[0],
        unit_dir_zyx=np.array([0.0, 0.0, -1.0]),
        t_crossings=np.array([0.0, 10.0, 20.0]),
        pts_zyx=rev_pts,
        step_support_zero=np.ones(2, dtype=np.int32),
        step_support_conflict=np.zeros(2, dtype=np.int32),
        confidence=np.ones(2, dtype=np.float32),
    )
    sc = score_mode_on_chords([(chord, [rev_seg])])
    assert sc["consecutive_dw1"]["exact_acc"] == 0.0
    assert sc["consecutive_dw1"]["sign_error_rate"] == 1.0
    assert sc["multi_wrap_dw2_10"]["exact_acc"] == 0.0
    assert sc["multi_wrap_dw2_10"]["sign_error_rate"] == 1.0
    assert sc["segment_purity"]["exact_segment_rate"] == 0.0


def test_out_of_order_interior_crossing_t_rejected() -> None:
    from windcert.export import ray_orientation

    u = np.array([0.0, 0.0, 1.0])
    orig = np.array([50.0, 100.0, 120.0])
    ts = np.array([10.0, 50.0, 20.0, 40.0])
    seg = CertifiedSegment(
        ray_id=0,
        origin_zyx=orig,
        unit_dir_zyx=u,
        t_crossings=ts,
        pts_zyx=orig[None, :] + ts[:, None] * u[None, :],
        step_support_zero=np.ones(3, dtype=np.int32),
        step_support_conflict=np.zeros(3, dtype=np.int32),
        confidence=np.ones(3, dtype=np.float32),
    )
    z_to_umb = interp1d([0.0, 1000.0], [[100.0, 100.0], [100.0, 100.0]], axis=0, fill_value="extrapolate")
    with pytest.raises(ValueError, match="non-decreasing"):
        ray_orientation(orig[None, :], u[None, :], ts, np.array([0, 4]), z_to_umb)
    with pytest.raises(ValueError, match="non-decreasing"):
        export_winding_inference_crossings([seg], "/tmp/should_not_exist_windcert_test")
