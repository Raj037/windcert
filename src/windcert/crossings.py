"""Normal-aligned ray generation, sub-voxel peak extraction, and multi-cue step gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from .io import SlabData


ModeName = Literal["M0", "M1", "M2", "M3"]


@dataclass(frozen=True)
class CrossingConfig:
    """Parameters for ray sampling, peak detection, and local step validation."""

    mode: ModeName = "M3"
    step_size_vx: float = 0.5
    smooth_sigma_vx: float = 0.85
    min_peak_height: float = 0.28
    min_peak_dist_vx: float = 3.5
    dphi_min: float = 0.55
    dphi_max: float = 1.45
    cos_trough_max: float = 0.25
    cos_peak_rescue_min: float = 0.45
    min_normal_dot: float = 0.45
    use_cos_rescue: bool = False


@dataclass
class RayCrossings:
    """Detected crossings and validated radial step edges along one straight ray."""

    ray_id: int
    origin_zyx: np.ndarray        # (3,) float64 in working coords
    unit_dir_zyx: np.ndarray      # (3,) float64 unit vector pointing outward
    t_crossings: np.ndarray       # (K,) float64 sorted distances along ray
    pts_zyx: np.ndarray           # (K, 3) float64 crossing positions
    peak_scores: np.ndarray       # (K,) float32 peak quality in [0, 1]
    peak_cos: np.ndarray          # (K,) float32 cos value at crossing
    step_valid: np.ndarray        # (max(0, K-1),) bool: whether k -> k+1 is locally valid
    step_dphi: np.ndarray         # (max(0, K-1),) float32 integrated DeltaPhi
    step_cos_min: np.ndarray      # (max(0, K-1),) float32 min cos on (k, k+1)
    step_normal_dot: np.ndarray   # (max(0, K-1),) float32 mean |n . u_dir|
    step_reason: list[str] = field(default_factory=list)


def _trilinear_sample_3d(arr: np.ndarray, pts_local_zyx: np.ndarray, *, order: int = 1) -> np.ndarray:
    """Sample a 3D slab array at fractional local (z, y, x) coordinates."""
    coords = pts_local_zyx.T  # (3, N)
    return ndi.map_coordinates(
        arr,
        coords,
        order=order,
        mode="nearest",
        prefilter=False,
    )


def _subvoxel_parabolic_offset(y_m1: float, y_0: float, y_p1: float) -> float:
    """Parabolic peak interpolation offset in [-0.5, 0.5] samples."""
    denom = y_m1 - 2.0 * y_0 + y_p1
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (y_m1 - y_p1) / denom
    return float(np.clip(delta, -0.5, 0.5))


def _integrate_step_metrics(
    slab: SlabData,
    p0_zyx: np.ndarray,
    p1_zyx: np.ndarray,
    u_dir_zyx: np.ndarray,
) -> tuple[float, bool, float, float]:
    """Compute (dphi_proj, all_valid, cos_min, mean_normal_dot) along p0 -> p1."""
    disp = p1_zyx - p0_zyx
    seg_len = float(np.linalg.norm(disp))
    if seg_len < 1e-6:
        return 0.0, False, 1.0, 0.0

    n_steps = max(16, int(np.ceil(seg_len * 4.0)))
    ts = (np.arange(n_steps, dtype=np.float64) + 0.5) / n_steps
    pts_zyx = p0_zyx[None, :] + ts[:, None] * disp[None, :]

    if not np.all(slab.contains_working(pts_zyx)):
        return float("nan"), False, 1.0, 0.0

    dens, valid = slab.sample_grad_mag(pts_zyx)
    valid_gm = bool(np.all(valid))

    n_vecs, n_val = slab.sample_normal(pts_zyx)
    dots = np.where(n_val, np.abs(n_vecs @ u_dir_zyx), 1.0)
    mean_dot = float(np.mean(dots))

    dphi = float(np.mean(dens * dots) * seg_len)
    cos_vals = slab.sample_cos(pts_zyx)
    cos_min = float(np.min(cos_vals))
    return dphi, valid_gm, cos_min, mean_dot


def detect_crossings_on_ray(
    slab: SlabData,
    origin_zyx: np.ndarray,
    unit_dir_zyx: np.ndarray,
    t_max: float,
    *,
    ray_id: int = 0,
    cfg: CrossingConfig | None = None,
) -> RayCrossings:
    """Detect papyrus wrap crossings along a straight ray and validate local radial steps."""
    if cfg is None:
        cfg = CrossingConfig()

    origin_zyx = np.asarray(origin_zyx, dtype=np.float64)
    unit_dir_zyx = np.asarray(unit_dir_zyx, dtype=np.float64)
    unit_dir_zyx = unit_dir_zyx / max(float(np.linalg.norm(unit_dir_zyx)), 1e-12)

    if t_max <= cfg.step_size_vx * 2:
        empty_pts = np.empty((0, 3), dtype=np.float64)
        return RayCrossings(
            ray_id=ray_id,
            origin_zyx=origin_zyx,
            unit_dir_zyx=unit_dir_zyx,
            t_crossings=np.empty((0,), dtype=np.float64),
            pts_zyx=empty_pts,
            peak_scores=np.empty((0,), dtype=np.float32),
            peak_cos=np.empty((0,), dtype=np.float32),
            step_valid=np.empty((0,), dtype=bool),
            step_dphi=np.empty((0,), dtype=np.float32),
            step_cos_min=np.empty((0,), dtype=np.float32),
            step_normal_dot=np.empty((0,), dtype=np.float32),
            step_reason=[],
        )

    ts = np.arange(0.0, t_max + 0.5 * cfg.step_size_vx, cfg.step_size_vx, dtype=np.float64)
    pts_zyx = origin_zyx[None, :] + ts[:, None] * unit_dir_zyx[None, :]
    in_bounds = slab.contains_working(pts_zyx)
    ts = ts[in_bounds]
    pts_zyx = pts_zyx[in_bounds]

    if len(ts) < 5:
        return RayCrossings(
            ray_id=ray_id,
            origin_zyx=origin_zyx,
            unit_dir_zyx=unit_dir_zyx,
            t_crossings=np.empty((0,), dtype=np.float64),
            pts_zyx=np.empty((0, 3), dtype=np.float64),
            peak_scores=np.empty((0,), dtype=np.float32),
            peak_cos=np.empty((0,), dtype=np.float32),
            step_valid=np.empty((0,), dtype=bool),
            step_dphi=np.empty((0,), dtype=np.float32),
            step_cos_min=np.empty((0,), dtype=np.float32),
            step_normal_dot=np.empty((0,), dtype=np.float32),
            step_reason=[],
        )

    surf_prof = slab.sample_surface(pts_zyx)
    cos_prof = slab.sample_cos(pts_zyx)
    _, gm_valid_prof = slab.sample_grad_mag(pts_zyx)

    sigma_samples = cfg.smooth_sigma_vx / cfg.step_size_vx
    surf_smooth = ndi.gaussian_filter1d(surf_prof.astype(np.float64), sigma=sigma_samples, mode="nearest")

    if cfg.mode in ("M0", "M1") or not cfg.use_cos_rescue:
        signal = surf_smooth
    else:
        # Optional cos-peak rescue inside valid lasagna regions where surface_m7 dropped out.
        cos_pos = np.clip(cos_prof, 0.0, 1.0)
        rescue = np.where(gm_valid_prof & (cos_prof >= cfg.cos_peak_rescue_min), cos_pos * 0.55, 0.0)
        signal = np.maximum(0.65 * surf_smooth + 0.35 * cos_pos, rescue)

    min_dist_samples = max(1, int(round(cfg.min_peak_dist_vx / cfg.step_size_vx)))
    peak_idx, _ = find_peaks(signal, height=cfg.min_peak_height, distance=min_dist_samples)

    # Sub-voxel refinement
    t_list: list[float] = []
    score_list: list[float] = []
    cos_list: list[float] = []
    for idx in peak_idx:
        if 0 < idx < len(signal) - 1:
            off = _subvoxel_parabolic_offset(signal[idx - 1], signal[idx], signal[idx + 1])
        else:
            off = 0.0
        t_val = float(ts[idx] + off * cfg.step_size_vx)
        t_list.append(t_val)
        score_list.append(float(signal[idx]))
        cos_list.append(float(cos_prof[idx]))

    # Merge double-peaks on the same sheet in M2/M3
    if cfg.mode in ("M2", "M3") and len(t_list) >= 2:
        merged_t: list[float] = [t_list[0]]
        merged_s: list[float] = [score_list[0]]
        merged_c: list[float] = [cos_list[0]]
        for k in range(1, len(t_list)):
            p_prev = origin_zyx + merged_t[-1] * unit_dir_zyx
            p_curr = origin_zyx + t_list[k] * unit_dir_zyx
            dphi, gm_ok, cos_min, _ = _integrate_step_metrics(slab, p_prev, p_curr, unit_dir_zyx)
            is_double_peak = gm_ok and (dphi < 0.45) and (cos_min > cfg.cos_trough_max)
            if is_double_peak:
                if score_list[k] > merged_s[-1]:
                    merged_t[-1] = t_list[k]
                    merged_s[-1] = score_list[k]
                    merged_c[-1] = cos_list[k]
            else:
                merged_t.append(t_list[k])
                merged_s.append(score_list[k])
                merged_c.append(cos_list[k])
        t_list, score_list, cos_list = merged_t, merged_s, merged_c

    t_arr = np.asarray(t_list, dtype=np.float64)
    pts_cross = (
        origin_zyx[None, :] + t_arr[:, None] * unit_dir_zyx[None, :]
        if len(t_arr)
        else np.empty((0, 3), dtype=np.float64)
    )
    n_steps = max(0, len(t_arr) - 1)
    step_valid = np.zeros((n_steps,), dtype=bool)
    step_dphi = np.zeros((n_steps,), dtype=np.float32)
    step_cos_min = np.zeros((n_steps,), dtype=np.float32)
    step_normal_dot = np.zeros((n_steps,), dtype=np.float32)
    reasons: list[str] = []

    for k in range(n_steps):
        dphi, gm_ok, cos_min, mean_dot = _integrate_step_metrics(
            slab, pts_cross[k], pts_cross[k + 1], unit_dir_zyx
        )
        step_dphi[k] = np.float32(dphi)
        step_cos_min[k] = np.float32(cos_min)
        step_normal_dot[k] = np.float32(mean_dot)

        if cfg.mode == "M0":
            step_valid[k] = True
            reasons.append("ok_m0")
            continue

        if not gm_ok or not np.isfinite(dphi):
            reasons.append("invalid_grad_mag")
            continue
        if dphi < cfg.dphi_min:
            reasons.append("dphi_too_small")
            continue
        if dphi > cfg.dphi_max:
            reasons.append("dphi_too_large_skip")
            continue

        if cfg.mode in ("M2", "M3"):
            if not np.isfinite(cos_min) or cos_min > cfg.cos_trough_max:
                reasons.append("no_cos_trough")
                continue
            if not np.isfinite(mean_dot) or mean_dot < cfg.min_normal_dot:
                reasons.append("oblique_normal")
                continue

        step_valid[k] = True
        reasons.append("ok")

    return RayCrossings(
        ray_id=ray_id,
        origin_zyx=origin_zyx,
        unit_dir_zyx=unit_dir_zyx,
        t_crossings=t_arr,
        pts_zyx=pts_cross,
        peak_scores=np.asarray(score_list, dtype=np.float32),
        peak_cos=np.asarray(cos_list, dtype=np.float32),
        step_valid=step_valid,
        step_dphi=step_dphi,
        step_cos_min=step_cos_min,
        step_normal_dot=step_normal_dot,
        step_reason=reasons,
    )


def choose_outward_ray_direction(
    slab: SlabData,
    seed_zyx: np.ndarray,
    *,
    use_lasagna_normal: bool = True,
) -> np.ndarray:
    """Return a unit direction vector pointing radially outward from the umbilicus.

    When ``use_lasagna_normal`` is True and the seed (or local 5x5 neighborhood)
    has a valid ``lasagna`` normal, align to the outward-oriented normal;
    otherwise fall back to the XY radial direction from the umbilicus.
    """
    seed_zyx = np.asarray(seed_zyx, dtype=np.float64)
    umb_yx = np.asarray(slab.z_to_umbilicus_yx(seed_zyx[0]), dtype=np.float64)
    radial_yx = seed_zyx[1:] - umb_yx
    r_norm = float(np.linalg.norm(radial_yx))
    if r_norm < 1e-6:
        radial_zyx = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        radial_zyx = np.array([0.0, radial_yx[0] / r_norm, radial_yx[1] / r_norm], dtype=np.float64)

    if not use_lasagna_normal:
        return radial_zyx

    n_arr, n_val = slab.sample_normal(seed_zyx[None, :])
    if bool(n_val[0]):
        n_vec = n_arr[0].astype(np.float64)
    else:
        offs = np.arange(-2, 3, dtype=np.float64)
        dy_g, dx_g = np.meshgrid(offs, offs, indexing="ij")
        q_pts = np.stack(
            [
                np.full(dy_g.size, seed_zyx[0]),
                seed_zyx[1] + dy_g.ravel(),
                seed_zyx[2] + dx_g.ravel(),
            ],
            axis=-1,
        )
        vecs_q, mask_q = slab.sample_normal(q_pts)
        if not np.any(mask_q):
            return radial_zyx
        vecs = vecs_q[mask_q].astype(np.float64)
        signs = np.where((vecs @ radial_zyx) >= 0.0, 1.0, -1.0)[:, None]
        n_vec = np.mean(vecs * signs, axis=0)
        n_norm = float(np.linalg.norm(n_vec))
        if n_norm < 1e-6:
            return radial_zyx
        n_vec /= n_norm

    if float(np.dot(n_vec, radial_zyx)) < 0.0:
        n_vec = -n_vec
    # Guard against degenerate near-vertical normal that wouldn't move outward radially
    if float(np.dot(n_vec, radial_zyx)) < 0.35:
        return radial_zyx
    return n_vec / max(float(np.linalg.norm(n_vec)), 1e-12)
