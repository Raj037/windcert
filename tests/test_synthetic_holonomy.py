"""Synthetic spiral tests proving plaquette holonomy catches local topological failures."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d

from windcert.crossings import CrossingConfig, RayCrossings, detect_crossings_on_ray
from windcert.holonomy import HolonomyConfig, certify_ray_with_holonomy, link_transverse_crossings
from windcert.io import SlabData


def _make_synthetic_spiral_slab(
    *,
    shape_zyx: tuple[int, int, int] = (7, 160, 160),
    center_yx: tuple[float, float] = (80.0, 20.0),
    spacing_vx: float = 12.0,
    n_wraps: int = 8,
    r0_vx: float = 20.0,
) -> SlabData:
    """Create a clean synthetic concentric/spiral slab with exact surface, cos, grad_mag, normals."""
    sz, sy, sx = shape_zyx
    z_g, y_g, x_g = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    dy = y_g - center_yx[0]
    dx = x_g - center_yx[1]
    r = np.hypot(dy, dx)
    w = (r - r0_vx) / spacing_vx

    # Sheets sit at integer w in [0, n_wraps - 1]
    dist_to_sheet = np.abs(w - np.round(w)) * spacing_vx
    in_scroll = (r >= r0_vx - 2.0) & (r <= r0_vx + (n_wraps - 1) * spacing_vx + 2.0)
    surf = np.where(in_scroll & (dist_to_sheet <= 1.4), 1.0, 0.0).astype(np.float32)

    cos_field = np.cos(2.0 * np.pi * w).astype(np.float32)
    gm_density = np.where(in_scroll, 1.0 / spacing_vx, 0.0).astype(np.float32)
    gm_valid = in_scroll.copy()

    r_safe = np.maximum(r, 1e-6)
    normal_zyx = np.stack([np.zeros_like(r), dy / r_safe, dx / r_safe], axis=-1).astype(np.float32)
    normal_valid = in_scroll.copy()
    normal_zyx[~normal_valid] = 0.0

    z_to_umb = interp1d([0.0, float(sz - 1)], [center_yx, center_yx], axis=0, fill_value="extrapolate")
    return SlabData(
        scroll="SYNTH",
        z0_working=0,
        z1_working=sz,
        y0_working=0,
        y1_working=sy,
        x0_working=0,
        x1_working=sx,
        working_shape_zyx=shape_zyx,
        base_per_working_voxel=1.0,
        surface_prob=surf,
        grad_mag_density=gm_density,
        grad_mag_valid=gm_valid,
        normal_zyx=normal_zyx,
        normal_valid=normal_valid,
        cos_field=cos_field,
        z_to_umbilicus_yx=z_to_umb,
    )


def _check_segments_exact(segments, expected_radii: np.ndarray, tol: float = 1.5) -> None:
    """Assert every certified segment matches consecutive true wraps with zero skips/splits."""
    assert len(segments) >= 1
    for seg in segments:
        # Match first crossing radius to nearest expected wrap index
        r_pt0 = float(np.hypot(seg.pts_zyx[0, 1] - 80.0, seg.pts_zyx[0, 2] - 20.0))
        idx0 = int(np.argmin(np.abs(expected_radii - r_pt0)))
        for k, pt in enumerate(seg.pts_zyx):
            r_pt = float(np.hypot(pt[1] - 80.0, pt[2] - 20.0))
            assert abs(r_pt - expected_radii[idx0 + k]) <= tol


def test_clean_synthetic_spiral_fully_certified() -> None:
    slab = _make_synthetic_spiral_slab()
    origin = np.array([3.0, 80.0, 36.0])  # r = 16 -> crossings at r = 20, 32, ..., 104
    u_dir = np.array([0.0, 0.0, 1.0])
    res = certify_ray_with_holonomy(
        slab,
        origin,
        u_dir,
        t_max=96.0,
        crossing_cfg=CrossingConfig(mode="M3"),
        holonomy_cfg=HolonomyConfig(),
    )
    assert len(res.center_ray.t_crossings) == 8
    assert res.step_certified.all()
    assert len(res.segments) == 1
    assert len(res.segments[0].pts_zyx) == 8


def test_single_ray_hole_rejected_by_phase_and_holonomy() -> None:
    slab = _make_synthetic_spiral_slab()
    # Inject a 1-ray hole at wrap k=3 (r = 56 -> x = 76) on center ray y=80 ONLY (width +/-1.5 vx)
    slab.surface_prob[:, 79:82, 73:79] = 0.0
    slab.cos_field[:, 79:82, 73:79] = -0.8

    origin = np.array([3.0, 80.0, 36.0])
    u_dir = np.array([0.0, 0.0, 1.0])

    # Baseline M0 blindly bridges the hole with a false sheet-skip step!
    m0 = detect_crossings_on_ray(slab, origin, u_dir, t_max=96.0, cfg=CrossingConfig(mode="M0"))
    assert len(m0.t_crossings) == 7
    assert m0.step_valid.all()  # M0 wrongly accepts the 2-wrap skip!

    # M3 catches the skip and splits into two clean certified chains (wraps 0..2 and wraps 4..7)
    res = certify_ray_with_holonomy(
        slab,
        origin,
        u_dir,
        t_max=96.0,
        crossing_cfg=CrossingConfig(mode="M3"),
        holonomy_cfg=HolonomyConfig(),
    )
    expected = 20.0 + 12.0 * np.arange(8)
    _check_segments_exact(res.segments, expected)
    total_certified_steps = sum(len(s.pts_zyx) - 1 for s in res.segments)
    assert total_certified_steps == 5  # (0->1, 1->2) + (4->5, 5->6, 6->7)


def test_y_junction_merger_caught_by_holonomy() -> None:
    slab = _make_synthetic_spiral_slab()
    # Inject a Y-junction merger on wraps 3 (x=76) & 4 (x=88) across center+right rays y in [78..85]
    # by collapsing them into one broad ridge centered at x=82 (only in surface + cos),
    # while left neighbors (y=72, y=76) remain clean 2-wrap structure.
    slab.surface_prob[:, 78:86, 74:91] = 0.0
    slab.surface_prob[:, 78:86, 80:84] = 1.0
    slab.cos_field[:, 78:86, 74:91] = -0.5
    slab.cos_field[:, 78:86, 80:84] = 0.9

    origin = np.array([3.0, 80.0, 36.0])
    u_dir = np.array([0.0, 0.0, 1.0])
    res = certify_ray_with_holonomy(
        slab,
        origin,
        u_dir,
        t_max=96.0,
        crossing_cfg=CrossingConfig(mode="M3"),
        holonomy_cfg=HolonomyConfig(allow_majority_override=False),
    )
    # Every step around the merged sheet (wrap 2->merged and merged->wrap 5) must NOT be certified
    # because left neighbor (y=76) has 2 wraps where center has 1 -> nonzero holonomy!
    expected = 20.0 + 12.0 * np.arange(8)
    # Verify no certified segment spans from x<=64 across to x>=100 in 2 steps
    assert len(res.segments) >= 1
    for seg in res.segments:
        xs = seg.pts_zyx[:, 2]
        assert not (xs.min() <= 65.0 and xs.max() >= 99.0 and len(xs) <= 4)
        # Clean inner (x<=64) and outer (x>=100) segments remain exact
        if xs.max() <= 66.0:
            _check_segments_exact([seg], expected)
        elif xs.min() >= 98.0:
            _check_segments_exact([seg], expected)


def test_double_peak_split_rejected_and_compressed_gap_isolated() -> None:
    slab = _make_synthetic_spiral_slab()
    # 1) Create a double-peak split around wrap 2 (x=64): two peaks 4 vx apart with high cos in between
    slab.surface_prob[:, 78:83, 61:68] = 0.0
    slab.surface_prob[:, 78:83, 61:63] = 1.0
    slab.surface_prob[:, 78:83, 66:68] = 1.0
    slab.cos_field[:, 78:83, 61:68] = 0.85

    # 2) Invalidate grad_mag in compressed gap between wraps 5 and 6 (x in 102..110)
    slab.grad_mag_valid[:, :, 102:111] = False
    slab.grad_mag_density[:, :, 102:111] = 0.0

    origin = np.array([3.0, 80.0, 36.0])
    u_dir = np.array([0.0, 0.0, 1.0])
    res = certify_ray_with_holonomy(
        slab,
        origin,
        u_dir,
        t_max=96.0,
        crossing_cfg=CrossingConfig(mode="M3"),
        holonomy_cfg=HolonomyConfig(),
    )
    # Double-peak must be merged -> wraps 0..5 certified as 1-to-1; gap 5->6 broken; 6->7 certified
    # Ensure no certified step has spacing < 6 vx (no unmerged double peak)
    assert len(res.segments) >= 1
    for seg in res.segments:
        diffs = np.linalg.norm(np.diff(seg.pts_zyx, axis=0), axis=1)
        assert np.all(diffs >= 8.0)
        # Ensure no certified step crosses the invalid gap x=102..110
        for a, b in zip(seg.pts_zyx[:-1, 2], seg.pts_zyx[1:, 2]):
            assert not (a <= 101.0 and b >= 111.0)


def test_link_transverse_crossings_ignores_nan_bridge_fields() -> None:
    slab = _make_synthetic_spiral_slab()
    # Inject NaN into cos_field and surface_prob along the transverse bridge around wrap 2 (x=64)
    slab.cos_field[:, 72:88, 60:68] = np.nan
    slab.surface_prob[:, 72:88, 60:68] = np.nan
    u = np.array([0.0, 0.0, 1.0])
    ray_a = detect_crossings_on_ray(slab, np.array([3.0, 80.0, 36.0]), u, t_max=96.0, cfg=CrossingConfig(mode="M3"))
    ray_b = detect_crossings_on_ray(slab, np.array([3.0, 84.0, 36.0]), u, t_max=96.0, cfg=CrossingConfig(mode="M3"))
    # Even if an artificial crossing sits at the NaN region, bridge must NOT match it
    nan_pt = np.array([[3.0, 80.0, 64.0]], dtype=np.float64)
    nan_pt_b = np.array([[3.0, 84.0, 64.0]], dtype=np.float64)
    ra_nan = RayCrossings(
        ray_id=0,
        origin_zyx=ray_a.origin_zyx,
        unit_dir_zyx=u,
        t_crossings=np.array([28.0]),
        pts_zyx=nan_pt,
        peak_scores=np.array([1.0], dtype=np.float32),
        peak_cos=np.array([1.0], dtype=np.float32),
        step_valid=np.zeros((0,), dtype=bool),
        step_dphi=np.zeros((0,), dtype=np.float32),
        step_cos_min=np.zeros((0,), dtype=np.float32),
        step_normal_dot=np.zeros((0,), dtype=np.float32),
        step_reason=[],
    )
    rb_nan = RayCrossings(
        ray_id=1,
        origin_zyx=ray_b.origin_zyx,
        unit_dir_zyx=u,
        t_crossings=np.array([28.0]),
        pts_zyx=nan_pt_b,
        peak_scores=np.array([1.0], dtype=np.float32),
        peak_cos=np.array([1.0], dtype=np.float32),
        step_valid=np.zeros((0,), dtype=bool),
        step_dphi=np.zeros((0,), dtype=np.float32),
        step_cos_min=np.zeros((0,), dtype=np.float32),
        step_normal_dot=np.zeros((0,), dtype=np.float32),
        step_reason=[],
    )
    assert link_transverse_crossings(slab, ra_nan, rb_nan, HolonomyConfig()) == {}


def test_tangent_basis_rejects_zero_and_nan() -> None:
    import pytest
    from windcert.holonomy import tangent_basis_zyx

    for bad in ([0.0, 0.0, 0.0], [float("nan"), 0.0, 1.0]):
        with pytest.raises(ValueError):
            tangent_basis_zyx(np.array(bad))
