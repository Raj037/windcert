"""Tests for certify_store external neural ray certification and inward-ray correction."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d

from windcert.certify_store import certify_external_ray_in_slab
from windcert.io import SlabData


def _make_spiral_slab() -> SlabData:
    sz, sy, sx = 7, 160, 160
    center_yx = (80.0, 20.0)
    spacing_vx = 12.0
    r0_vx = 20.0
    _, y_g, x_g = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    dy = y_g - center_yx[0]
    dx = x_g - center_yx[1]
    r = np.hypot(dy, dx)
    w = (r - r0_vx) / spacing_vx
    in_scroll = (r >= r0_vx - 2.0) & (r <= r0_vx + 7 * spacing_vx + 2.0)
    surf = np.where(in_scroll & (np.abs(w - np.round(w)) * spacing_vx <= 1.4), 1.0, 0.0).astype(np.float32)
    cos_field = np.cos(2.0 * np.pi * w).astype(np.float32)
    gm_density = np.where(in_scroll, 1.0 / spacing_vx, 0.0).astype(np.float32)
    r_safe = np.maximum(r, 1e-6)
    normal_zyx = np.stack([np.zeros_like(r), dy / r_safe, dx / r_safe], axis=-1).astype(np.float32)
    normal_zyx[~in_scroll] = 0.0
    z_to_umb = interp1d([0.0, float(sz - 1)], [center_yx, center_yx], axis=0, fill_value="extrapolate")
    return SlabData(
        scroll="SYNTH",
        z0_working=0,
        z1_working=sz,
        y0_working=0,
        y1_working=sy,
        x0_working=0,
        x1_working=sx,
        working_shape_zyx=(sz, sy, sx),
        base_per_working_voxel=1.0,
        surface_prob=surf,
        grad_mag_density=gm_density,
        grad_mag_valid=in_scroll.copy(),
        normal_zyx=normal_zyx,
        normal_valid=in_scroll.copy(),
        cos_field=cos_field,
        z_to_umbilicus_yx=z_to_umb,
    )


def test_certify_external_ray_splits_skip_and_reorients_inward() -> None:
    slab = _make_spiral_slab()
    # External ray at y=80 with crossings at wraps [0, 1, 2, (skip 3!), 4, 5, 6]
    # Note: crossing_level increments by +1 even across the skipped wrap!
    origin = np.array([3.0, 80.0, 16.0], dtype=np.float64)
    step = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # True wraps sit at r = 20, 32, 44, 56, 68, 80, 92 -> x = 40, 52, 64, 76, 88, 100, 112
    # t from x=16 -> 24, 36, 48, [skip 60], 72, 84, 96
    t_crossings = np.array([24.0, 36.0, 48.0, 72.0, 84.0, 96.0], dtype=np.float64)
    levels = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)

    segs, stats = certify_external_ray_in_slab(
        slab, origin, step, t_crossings, levels, ray_id=1, orient_sign=1.0
    )
    assert stats["raw_steps"] == 5
    # Step 2->3 (x=64 to x=88) skipped wrap x=76 -> MUST be rejected!
    assert len(segs) == 2
    assert len(segs[0].pts_zyx) == 3  # x = 40, 52, 64
    assert len(segs[1].pts_zyx) == 3  # x = 88, 100, 112

    # Inward ray (pointing -x, decreasing radius) must be canonicalized outward cleanly
    inward_origin = np.array([3.0, 80.0, 120.0], dtype=np.float64)
    inward_step = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    inward_t = np.array([8.0, 20.0, 32.0, 44.0], dtype=np.float64)  # x = 112, 100, 88, 76
    inward_lvl = np.array([0, 1, 2, 3], dtype=np.int32)

    segs_in, _ = certify_external_ray_in_slab(
        slab, inward_origin, inward_step, inward_t, inward_lvl, ray_id=2, orient_sign=-1.0
    )
    assert len(segs_in) == 1
    assert len(segs_in[0].pts_zyx) == 4
    # Must now point outward (+x)
    assert segs_in[0].unit_dir_zyx[2] > 0.99
    assert segs_in[0].pts_zyx[0, 2] < segs_in[0].pts_zyx[-1, 2]
