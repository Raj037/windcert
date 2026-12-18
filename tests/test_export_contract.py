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
