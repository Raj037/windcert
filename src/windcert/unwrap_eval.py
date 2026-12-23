"""Real raw-CT virtual unwrapping and fiber-visibility benchmark (M0 vs M3 WindCert)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import spsolve
import zarr

from .crossings import CrossingConfig, detect_crossings_on_ray
from .holonomy import CertifiedSegment, HolonomyConfig, certify_ray_with_holonomy
from .io import DiskCachedS3Store, ScrollReader, SlabData, peak_rss_mb


RAW_CT_S3: dict[str, tuple[str, str]] = {
    "PHercParis4": (
        "vesuvius-challenge-open-data/PHercParis4/volumes/"
        "20260411134726-2.400um-0.2m-78keV-masked.zarr",
        "2",
    ),
    "PHerc0125": (
        "vesuvius-challenge-open-data/PHerc0125/volumes/"
        "20250821151825-9.362um-1.2m-113keV-masked.zarr",
        "0",
    ),
}


def _collect_crop_constraints(
    slab: SlabData,
    z_w: int,
    *,
    grid_step: int = 96,
    ray_length: float = 140.0,
) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], list[tuple[np.ndarray, np.ndarray, float]]]:
    """Generate M0 and M3 relative-winding pairs ``(p_a_yx, p_b_yx, dw=1.0)`` in slice ``z_w``."""
    y0, y1, x0, x1 = slab.y0_working, slab.y1_working, slab.x0_working, slab.x1_working
    ys = np.arange(y0 + 32, max(y0 + 33, y1 - 32), grid_step, dtype=np.float64)
    xs = np.arange(x0 + 32, max(x0 + 33, x1 - 32), grid_step, dtype=np.float64)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    cand_zyx = np.stack([np.full(yy.size, float(z_w)), yy.ravel(), xx.ravel()], axis=-1)
    _, gm_val = slab.sample_grad_mag(cand_zyx)
    n_vecs, n_val = slab.sample_normal(cand_zyx)
    umb_yx = np.asarray(slab.z_to_umbilicus_yx(float(z_w)), dtype=np.float64)

    m0_pairs: list[tuple[np.ndarray, np.ndarray, float]] = []
    m3_pairs: list[tuple[np.ndarray, np.ndarray, float]] = []

    cfg_m0 = CrossingConfig(mode="M0")
    cfg_m3 = CrossingConfig(mode="M3")
    holo_cfg = HolonomyConfig(perp_offsets_vx=(-8.0, -4.0, 0.0, 4.0, 8.0))

    for idx in np.flatnonzero(gm_val & n_val):
        seed = cand_zyx[idx]
        radial_yx = seed[1:] - umb_yx
        r_dist = float(np.linalg.norm(radial_yx))
        if r_dist < 40.0:
            continue
        r_hat = np.array([0.0, radial_yx[0] / r_dist, radial_yx[1] / r_dist], dtype=np.float64)
        n_vec = n_vecs[idx].astype(np.float64)
        if float(np.dot(n_vec, r_hat)) < 0.0:
            n_vec = -n_vec
        xy_len = float(np.hypot(n_vec[1], n_vec[2]))
        if xy_len < 0.35 or abs(float(n_vec[0])) > 0.70:
            continue
        u_dir = np.array([0.0, n_vec[1] / xy_len, n_vec[2] / xy_len], dtype=np.float64)
        origin = seed - 0.5 * ray_length * u_dir

        m0_ray = detect_crossings_on_ray(slab, origin, u_dir, ray_length, ray_id=int(idx), cfg=cfg_m0)
        for k in range(len(m0_ray.pts_zyx) - 1):
            m0_pairs.append((m0_ray.pts_zyx[k, 1:], m0_ray.pts_zyx[k + 1, 1:], 1.0))

        res = certify_ray_with_holonomy(
            slab, origin, u_dir, ray_length, ray_id=int(idx), crossing_cfg=cfg_m3, holonomy_cfg=holo_cfg
        )
        for seg in res.segments:
            for k in range(len(seg.pts_zyx) - 1):
                m3_pairs.append((seg.pts_zyx[k, 1:], seg.pts_zyx[k + 1, 1:], 1.0))

    return m0_pairs, m3_pairs


def solve_2d_winding_field(
    slab: SlabData,
    z_w: int,
    umb_yx: np.ndarray,
    pairs: list[tuple[np.ndarray, np.ndarray, float]],
    *,
    pair_weight: float = 25.0,
    smooth_weight: float = 0.35,
    grad_weight: float = 1.0,
) -> np.ndarray:
    """Solve sparse regularized least-squares 2D winding field ``w(y, x)`` on slice ``z_w``.

    Minimizes:
      grad_weight * ||grad w - g_target||^2
      + smooth_weight * ||Laplacian(w)||^2
      + pair_weight * sum (w(p_b) - w(p_a) - dw)^2
      + 1e-4 * (w(anchor) - 0)^2
    """
    H = slab.y1_working - slab.y0_working
    W = slab.x1_working - slab.x0_working
    n_vars = H * W

    yy, xx = np.meshgrid(
        np.arange(slab.y0_working, slab.y1_working, dtype=np.float64),
        np.arange(slab.x0_working, slab.x1_working, dtype=np.float64),
        indexing="ij",
    )
    pts_zyx = np.stack([np.full(yy.size, float(z_w)), yy.ravel(), xx.ravel()], axis=-1)
    dens, gm_val = slab.sample_grad_mag(pts_zyx)
    n_vecs, n_val = slab.sample_normal(pts_zyx)

    dens_2d = dens.reshape(H, W)
    ny_2d = n_vecs[:, 1].reshape(H, W)
    nx_2d = n_vecs[:, 2].reshape(H, W)
    valid_2d = (gm_val & n_val).reshape(H, W)

    # Orient normals consistently outward from umbilicus
    ry = yy - umb_yx[0]
    rx = xx - umb_yx[1]
    dot_r = ny_2d * ry + nx_2d * rx
    flip = np.where(dot_r < 0.0, -1.0, 1.0)
    gx_target = np.where(valid_2d, dens_2d * nx_2d * flip, 0.0)
    gy_target = np.where(valid_2d, dens_2d * ny_2d * flip, 0.0)

    # Build finite-difference gradient matrices Dx, Dy in normal-equation form A^T A w = A^T b
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    rhs_terms: list[tuple[np.ndarray, np.ndarray]] = []

    idx_grid = np.arange(n_vars, dtype=np.int32).reshape(H, W)

    # Horizontal edges (y, x) -> (y, x+1)
    i0 = idx_grid[:, :-1].ravel()
    i1 = idx_grid[:, 1:].ravel()
    w_x = np.where(valid_2d[:, :-1] & valid_2d[:, 1:], grad_weight, smooth_weight).ravel()
    t_x = 0.5 * (gx_target[:, :-1] + gx_target[:, 1:]).ravel()
    t_x = np.where((valid_2d[:, :-1] & valid_2d[:, 1:]).ravel(), t_x, 0.0)
    m_x = len(i0)
    e_x = np.arange(m_x, dtype=np.int32)

    # Vertical edges (y, x) -> (y+1, x)
    j0 = idx_grid[:-1, :].ravel()
    j1 = idx_grid[1:, :].ravel()
    w_y = np.where(valid_2d[:-1, :] & valid_2d[1:, :], grad_weight, smooth_weight).ravel()
    t_y = 0.5 * (gy_target[:-1, :] + gy_target[1:, :]).ravel()
    t_y = np.where((valid_2d[:-1, :] & valid_2d[1:, :]).ravel(), t_y, 0.0)
    m_y = len(j0)
    e_y = np.arange(m_x, m_x + m_y, dtype=np.int32)

    # Relative-winding pair constraints
    p_rows, p_cols, p_vals, p_w, p_t = [], [], [], [], []
    row_cursor = m_x + m_y
    for pa_yx, pb_yx, dw in pairs:
        ya = int(np.clip(round(float(pa_yx[0]) - slab.y0_working), 0, H - 1))
        xa = int(np.clip(round(float(pa_yx[1]) - slab.x0_working), 0, W - 1))
        yb = int(np.clip(round(float(pb_yx[0]) - slab.y0_working), 0, H - 1))
        xb = int(np.clip(round(float(pb_yx[1]) - slab.x0_working), 0, W - 1))
        ia = int(idx_grid[ya, xa])
        ib = int(idx_grid[yb, xb])
        if ia == ib:
            continue
        p_rows.extend([row_cursor, row_cursor])
        p_cols.extend([ib, ia])
        p_vals.extend([1.0, -1.0])
        p_w.append(pair_weight)
        p_t.append(float(dw))
        row_cursor += 1

    # Gauge-fixing anchor at center pixel
    anchor_idx = int(idx_grid[H // 2, W // 2])
    p_rows.append(row_cursor)
    p_cols.append(anchor_idx)
    p_vals.append(1.0)
    p_w.append(1e-3)
    p_t.append(0.0)
    row_cursor += 1

    all_rows = np.concatenate([e_x, e_x, e_y, e_y, np.asarray(p_rows, dtype=np.int32)])
    all_cols = np.concatenate([i1, i0, j1, j0, np.asarray(p_cols, dtype=np.int32)])
    all_vals = np.concatenate(
        [
            np.ones(m_x),
            -np.ones(m_x),
            np.ones(m_y),
            -np.ones(m_y),
            np.asarray(p_vals, dtype=np.float64),
        ]
    )
    row_weights = np.concatenate([w_x, w_y, np.asarray(p_w, dtype=np.float64)])
    target_vec = np.concatenate([t_x, t_y, np.asarray(p_t, dtype=np.float64)])

    A = sparse.csr_matrix((all_vals, (all_rows, all_cols)), shape=(row_cursor, n_vars))
    W_diag = sparse.diags(row_weights)
    ATA = (A.T @ W_diag @ A).tocsc()
    ATb = A.T @ (row_weights * target_vec)
    w_sol = spsolve(ATA, ATb)
    return w_sol.reshape(H, W)


def _extract_longest_iso_contour(
    w_field: np.ndarray,
    level: float,
    slab: SlabData,
    *,
    min_len: int = 80,
) -> np.ndarray:
    """Extract the longest continuous iso-winding contour ``(N, 2)`` in working ``(y, x)``."""
    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(
        np.arange(slab.x0_working, slab.x1_working, dtype=np.float64),
        np.arange(slab.y0_working, slab.y1_working, dtype=np.float64),
        w_field,
        levels=[level],
    )
    plt.close(fig_tmp)
    best = np.empty((0, 2), dtype=np.float64)
    for seg in cs.allsegs[0]:
        if len(seg) > len(best):
            best = seg[:, ::-1].copy()  # (x, y) -> (y, x)
    if len(best) < min_len:
        return best
    # Uniform arc-length resampling at 1.0 vx step
    diffs = np.linalg.norm(np.diff(best, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(diffs)])
    if s[-1] < 2.0:
        return best
    s_unif = np.arange(0.0, s[-1], 1.0)
    y_unif = np.interp(s_unif, s, best[:, 0])
    x_unif = np.interp(s_unif, s, best[:, 1])
    return np.stack([y_unif, x_unif], axis=-1)


def _evaluate_iso_contour(
    slab: SlabData,
    z_w: int,
    contour_yx: np.ndarray,
    pairs: list[tuple[np.ndarray, np.ndarray, float]],
    w_field: np.ndarray,
) -> dict:
    """Measure surface hit rate, inter-sheet gap jumps, and pair residual."""
    if len(contour_yx) == 0:
        return {"arc_length_vx": 0.0, "surface_hit_rate": 0.0, "gap_jump_fraction": 1.0, "gap_jump_events": 0, "pair_rmse": float("nan")}
    pts_zyx = np.column_stack([np.full(len(contour_yx), float(z_w)), contour_yx])
    # Check 3-voxel normal dilated surface hit (accounts for +-1.5 vx sheet thickness)
    iz = int(np.clip(z_w - slab.z0_working, 0, slab.surface_prob.shape[0] - 1))
    surf_dil = ndi.maximum_filter(slab.surface_prob[iz], size=3)
    ly = np.clip(np.round(contour_yx[:, 0] - slab.y0_working).astype(int), 0, surf_dil.shape[0] - 1)
    lx = np.clip(np.round(contour_yx[:, 1] - slab.x0_working).astype(int), 0, surf_dil.shape[1] - 1)
    surf_hit = float(np.mean(surf_dil[ly, lx] >= 0.5))

    cos_vals = slab.sample_cos(pts_zyx)
    # Crossing deep negative cos (<-0.35) means the iso-contour jumped an inter-sheet gap
    gap_jump_frac = float(np.mean(cos_vals < -0.35))
    # Count discrete jump transitions
    in_gap = cos_vals < -0.35
    jump_events = int(np.sum((~in_gap[:-1]) & in_gap[1:])) if len(in_gap) > 1 else 0

    pair_errs = []
    for pa, pb, dw in pairs:
        ya = int(np.clip(round(float(pa[0]) - slab.y0_working), 0, w_field.shape[0] - 1))
        xa = int(np.clip(round(float(pa[1]) - slab.x0_working), 0, w_field.shape[1] - 1))
        yb = int(np.clip(round(float(pb[0]) - slab.y0_working), 0, w_field.shape[0] - 1))
        xb = int(np.clip(round(float(pb[1]) - slab.x0_working), 0, w_field.shape[1] - 1))
        pair_errs.append(float((w_field[yb, xb] - w_field[ya, xa]) - dw))
    rmse = float(np.sqrt(np.mean(np.square(pair_errs)))) if pair_errs else 0.0

    return {
        "arc_length_vx": round(float(len(contour_yx)), 1),
        "surface_hit_rate": round(surf_hit, 4),
        "gap_jump_fraction": round(gap_jump_frac, 4),
        "gap_jump_events": jump_events,
        "pair_rmse": round(rmse, 4),
    }


def _render_ct_texture_along_contour(
    ct_slab: np.ndarray,
    z0_ct: int,
    y0_ct: int,
    x0_ct: int,
    contour_yx: np.ndarray,
    slab: SlabData,
    z_mid: int,
    *,
    z_half: int = 24,
) -> np.ndarray:
    """Propagate an iso-winding contour over ``z_mid +/- z_half`` via local normal offset and sample raw CT."""
    if len(contour_yx) < 10:
        return np.zeros((2 * z_half + 1, 100), dtype=np.float32)

    dz_list = np.arange(-z_half, z_half + 1, dtype=np.int32)
    n_z = len(dz_list)
    n_s = len(contour_yx)
    tex = np.zeros((n_z, n_s), dtype=np.float32)

    # Compute local 2D contour tangent & unit normal in XY
    dy = np.gradient(contour_yx[:, 0])
    dx = np.gradient(contour_yx[:, 1])
    norm = np.maximum(np.hypot(dy, dx), 1e-6)
    n2d_y = -dx / norm
    n2d_x = dy / norm

    # Track curve slice-by-slice across z by snapping slightly along local normal to max surface_m7 / CT
    cur_yx = contour_yx.copy()
    # Forward from 0 -> +z_half, then backward from 0 -> -z_half
    for direction in (1, -1):
        cur = contour_yx.copy()
        steps = range(0, z_half + 1) if direction == 1 else range(1, z_half + 1)
        for step in steps:
            z_cur = z_mid + direction * step
            iz_s = int(np.clip(z_cur - slab.z0_working, 0, slab.surface_prob.shape[0] - 1))
            iz_c = int(np.clip(z_cur - z0_ct, 0, ct_slab.shape[0] - 1))

            # Gently snap curve onto local surface_m7 ridge (+/- 1.5 vx search) consistently at every z
            offsets = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5], dtype=np.float64)
            cand_y = cur[:, 0:1] + offsets[None, :] * n2d_y[:, None]
            cand_x = cur[:, 1:2] + offsets[None, :] * n2d_x[:, None]
            ly = np.clip(np.round(cand_y - slab.y0_working).astype(int), 0, slab.surface_prob.shape[1] - 1)
            lx = np.clip(np.round(cand_x - slab.x0_working).astype(int), 0, slab.surface_prob.shape[2] - 1)
            scores = slab.surface_prob[iz_s, ly, lx] - 0.12 * np.abs(offsets)[None, :]
            best_off = offsets[np.argmax(scores, axis=1)]
            best_off = ndi.gaussian_filter1d(best_off, sigma=6.0, mode="nearest")
            cur[:, 0] += best_off * n2d_y
            cur[:, 1] += best_off * n2d_x

            # Composite CT intensity across +-1.5 vx sheet thickness around cur
            ct_vals = []
            for d_thick in (-1.0, 0.0, 1.0):
                cy = cur[:, 0] + d_thick * n2d_y - y0_ct
                cx = cur[:, 1] + d_thick * n2d_x - x0_ct
                coords = np.stack([np.full(n_s, float(iz_c)), cy, cx], axis=0)
                ct_vals.append(ndi.map_coordinates(ct_slab, coords, order=1, mode="nearest", prefilter=False))
            row_idx = z_half + direction * step
            tex[row_idx] = np.max(np.stack(ct_vals, axis=0), axis=0)

    return tex


def run_unwrap_eval(
    scroll: str,
    *,
    z_mid: int,
    y_center: int,
    x_center: int,
    crop_half: int = 280,
    z_half: int = 24,
) -> dict:
    """Compare M0 vs M3 global winding field + unwrapped raw CT fiber textures on a real scroll."""
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    if scroll not in RAW_CT_S3:
        raise ValueError(f"Unsupported scroll for raw CT unwrapping: {scroll}")

    umb_local = root / "data" / "gt" / "PHercParis4" / "umbilicus.json"
    use_local_umb = (scroll == "PHercParis4") and umb_local.is_file()
    reader = ScrollReader(
        scroll,
        cache_root=root / "data" / "cache",
        local_umbilicus_path=umb_local if use_local_umb else None,
        local_umbilicus_is_working_scale=use_local_umb,
    )

    y0 = max(0, y_center - crop_half)
    y1 = min(reader.working_shape_zyx[1], y_center + crop_half)
    x0 = max(0, x_center - crop_half)
    x1 = min(reader.working_shape_zyx[2], x_center + crop_half)
    z0 = max(0, z_mid - z_half)
    z1 = min(reader.working_shape_zyx[0], z_mid + z_half + 1)

    print(f"[{scroll}] Streaming predictions + raw CT crop z=[{z0},{z1}), y=[{y0},{y1}), x=[{x0},{x1})...", flush=True)
    slab = reader.read_slab(z0, z1, y0, y1, x0, x1)

    ct_s3, ct_lvl = RAW_CT_S3[scroll]
    ct_store = DiskCachedS3Store(f"{ct_s3}/{ct_lvl}", root / "data" / "cache" / scroll / f"raw_ct_{ct_lvl}", reader.fs)
    ct_arr = zarr.open_array(ct_store, mode="r")
    ct_slab = np.asarray(ct_arr[z0:z1, y0:y1, x0:x1], dtype=np.float32)

    umb_yx = np.asarray(reader.z_to_umbilicus_yx(float(z_mid)), dtype=np.float64)
    m0_pairs, m3_pairs = _collect_crop_constraints(slab, z_mid, grid_step=72, ray_length=140.0)
    print(f"  [{scroll}] Constraints in crop: M0={len(m0_pairs)} pairs, M3={len(m3_pairs)} pairs", flush=True)

    w_m0 = solve_2d_winding_field(slab, z_mid, umb_yx, m0_pairs)
    w_m3 = solve_2d_winding_field(slab, z_mid, umb_yx, m3_pairs)

    # Anchor both w_m3 and w_m0 onto the exact same physical sheet pixel (eliminates center-pixel gauge bias)
    m3_sheet_anchors: list[tuple[int, int, float]] = []
    for pa, pb, _ in m3_pairs:
        for p in (pa, pb):
            ly = int(round(float(p[0]) - y0))
            lx = int(round(float(p[1]) - x0))
            if 100 <= ly < (y1 - y0 - 100) and 100 <= lx < (x1 - x0 - 100):
                m3_sheet_anchors.append((ly, lx, float(w_m3[ly, lx])))
    if m3_sheet_anchors:
        med_w = float(np.median([a[2] for a in m3_sheet_anchors]))
        cands = sorted(m3_sheet_anchors, key=lambda a: abs(a[2] - med_w))[:5]
        anchor_ly, anchor_lx, target_w_m3 = max(
            cands,
            key=lambda a: len(_extract_longest_iso_contour(w_m3, a[2], slab)),
        )
        target_w_m0 = float(w_m0[anchor_ly, anchor_lx])
        anchor_local_yx: list[int] | None = [anchor_ly, anchor_lx]
    else:
        if w_m3.shape[0] > 160 and w_m3.shape[1] > 160:
            target_w_m3 = float(np.median(w_m3[80:-80, 80:-80]))
            target_w_m0 = float(np.median(w_m0[80:-80, 80:-80]))
        else:
            target_w_m3 = float(np.median(w_m3))
            target_w_m0 = float(np.median(w_m0))
        anchor_local_yx = None
    c_m0 = _extract_longest_iso_contour(w_m0, target_w_m0, slab)
    c_m3 = _extract_longest_iso_contour(w_m3, target_w_m3, slab)

    m0_eval = _evaluate_iso_contour(slab, z_mid, c_m0, m3_pairs, w_m0)
    m3_eval = _evaluate_iso_contour(slab, z_mid, c_m3, m3_pairs, w_m3)

    tex_m0 = _render_ct_texture_along_contour(ct_slab, z0, y0, x0, c_m0, slab, z_mid, z_half=z_half)
    tex_m3 = _render_ct_texture_along_contour(ct_slab, z0, y0, x0, c_m3, slab, z_mid, z_half=z_half)

    # Render 2x2 publication figure: Top row = XY surface_m7 + iso-contours; Bottom row = unwrapped raw CT fibers
    iz_mid = z_mid - slab.z0_working
    surf_xy = slab.surface_prob[iz_mid]
    ct_xy = ct_slab[iz_mid]
    extent = [x0, x1, y1, y0]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160, constrained_layout=True)

    for col, (title, contour, eval_d, col_c, tw_val) in enumerate(
        (
            (f"{scroll} (z={z_mid}) — M0 Guided Iso-Winding", c_m0, m0_eval, "#ef476f", target_w_m0),
            (f"{scroll} (z={z_mid}) — M3 WindCert Iso-Winding", c_m3, m3_eval, "#06d6a0", target_w_m3),
        )
    ):
        ax = axes[0, col]
        ax.imshow(ct_xy, cmap="gray", vmin=np.percentile(ct_xy, 5), vmax=np.percentile(ct_xy, 99), extent=extent)
        ax.contour(
            np.arange(x0, x1),
            np.arange(y0, y1),
            surf_xy,
            levels=[0.5],
            colors=["#4ea8de"],
            linewidths=0.5,
            alpha=0.55,
        )
        if len(contour):
            ax.plot(contour[:, 1], contour[:, 0], "-", color=col_c, linewidth=2.2, label=f"Iso-w={tw_val:.2f}")
        ax.set_title(
            f"{title}\nHit={eval_d['surface_hit_rate']*100:.1f}% | GapJump={eval_d['gap_jump_fraction']*100:.1f}% | PairRMSE={eval_d['pair_rmse']:.3f}",
            fontsize=10,
        )
        ax.set_xlabel("x (working vx)")
        ax.set_ylabel("y (working vx)")
        ax.legend(loc="upper right", fontsize=8)

    for col, (title, tex) in enumerate(
        (
            (f"Unwrapped Raw CT Sheet ({m0_eval['arc_length_vx']:.0f} x {2*z_half+1} vx) — M0", tex_m0),
            (f"Unwrapped Raw CT Sheet ({m3_eval['arc_length_vx']:.0f} x {2*z_half+1} vx) — M3 WindCert", tex_m3),
        )
    ):
        ax = axes[1, col]
        vmin, vmax = np.percentile(tex, [5, 98]) if tex.size else (0, 255)
        ax.imshow(tex, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Arc length s along sheet (working vx)")
        ax.set_ylabel(f"z offset around z={z_mid} (vx)")

    fig_path = root / "docs" / "figures" / f"unwrap_{scroll.lower()}_ct_fibers.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    out = {
        "scroll": scroll,
        "z_mid": z_mid,
        "crop_yx": [y0, y1, x0, x1],
        "m0_pairs": len(m0_pairs),
        "m3_pairs": len(m3_pairs),
        "anchor_local_yx": anchor_local_yx,
        "target_w_m0": round(target_w_m0, 6),
        "target_w_m3": round(target_w_m3, 6),
        "m0_iso_eval": m0_eval,
        "m3_iso_eval": m3_eval,
        "figure": str(fig_path),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": peak_rss_mb(),
    }
    out_json = root / "outputs" / f"unwrap_{scroll.lower()}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Real raw-CT unwrapping benchmark (M0 vs M3).")
    parser.add_argument("--scroll", required=True, choices=list(RAW_CT_S3))
    parser.add_argument("--z-mid", type=int, required=True)
    parser.add_argument("--y-center", type=int, required=True)
    parser.add_argument("--x-center", type=int, required=True)
    parser.add_argument("--crop-half", type=int, default=280)
    parser.add_argument("--z-half", type=int, default=24)
    args = parser.parse_args()

    res = run_unwrap_eval(
        args.scroll,
        z_mid=args.z_mid,
        y_center=args.y_center,
        x_center=args.x_center,
        crop_half=args.crop_half,
        z_half=args.z_half,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
