"""Unit tests for Lasagna decoding and umbilicus interpolation."""

from __future__ import annotations

import json
import numpy as np

from windcert.io import (
    decode_lasagna_cos,
    decode_lasagna_grad_mag,
    decode_lasagna_normal_zyx,
    load_umbilicus_z_to_yx,
)


def test_decode_lasagna_normal_zyx_matches_losses_formula() -> None:
    # (0, 0) is invalid; (128, 128) is pure +z; (255, 128) is pure +x; (128, 255) is pure +y
    nx_u8 = np.array([[0, 128, 255, 128]], dtype=np.uint8)
    ny_u8 = np.array([[0, 128, 128, 255]], dtype=np.uint8)

    vec, valid = decode_lasagna_normal_zyx(nx_u8, ny_u8)
    assert valid.tolist() == [[False, True, True, True]]
    np.testing.assert_allclose(vec[0, 0], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(vec[0, 1], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(vec[0, 2], [0.0, 0.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(vec[0, 3], [0.0, 1.0, 0.0], atol=1e-5)


def test_decode_lasagna_normal_masks_zero_grad_mag() -> None:
    nx_u8 = np.array([200, 200], dtype=np.uint8)
    ny_u8 = np.array([128, 128], dtype=np.uint8)
    gm_u8 = np.array([0, 40], dtype=np.uint8)

    vec, valid = decode_lasagna_normal_zyx(nx_u8, ny_u8, grad_mag_u8=gm_u8)
    assert valid.tolist() == [False, True]
    np.testing.assert_allclose(vec[0], [0.0, 0.0, 0.0])
    assert np.isclose(np.linalg.norm(vec[1]), 1.0, atol=1e-6)


def test_decode_lasagna_grad_mag_scaling_2um_vs_9um() -> None:
    # 2.4 um base -> 9.6 um working (base_per_working=4, grad_mag_factor=0.25)
    # 25 working voxels per wrap -> density_per_working = 0.04 windings/vx -> uint8=40
    gm_u8 = np.array([0, 40], dtype=np.uint8)
    dens_2um, val_2um = decode_lasagna_grad_mag(
        gm_u8, grad_mag_factor=0.25, grad_mag_encode_scale=1000.0, base_per_working_voxel=4.0
    )
    assert val_2um.tolist() == [False, True]
    assert np.isclose(dens_2um[1] * 25.0, 1.0, atol=1e-6)

    # 9.36 um base -> 9.36 um working (base_per_working=1, grad_mag_factor=1.0)
    dens_9um, val_9um = decode_lasagna_grad_mag(
        gm_u8, grad_mag_factor=1.0, grad_mag_encode_scale=1000.0, base_per_working_voxel=1.0
    )
    assert val_9um.tolist() == [False, True]
    assert np.isclose(dens_9um[1] * 25.0, 1.0, atol=1e-6)


def test_decode_lasagna_cos_and_umbilicus_scale(tmp_path) -> None:
    cos_vals = decode_lasagna_cos(np.array([0, 128, 255], dtype=np.uint8))
    assert np.isclose(cos_vals[0], -1.0, atol=1e-5)
    assert abs(cos_vals[1]) < 0.01
    assert np.isclose(cos_vals[2], 1.0, atol=1e-5)

    umb_file = tmp_path / "umb.json"
    umb_file.write_text(
        json.dumps(
            {
                "control_points": [
                    {"x": 400, "y": 800, "z": 100},
                    {"x": 440, "y": 840, "z": 300},
                ]
            }
        )
    )
    fn = load_umbilicus_z_to_yx(umb_file, coordinate_scale=0.25)
    yx = fn(50.0)  # z=200 in base -> 50 in L2 -> midpoint (y=205, x=105)
    np.testing.assert_allclose(yx, [205.0, 105.0], atol=1e-5)
