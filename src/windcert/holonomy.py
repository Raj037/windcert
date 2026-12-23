"""Transverse ridge linking and 2D/3D plaquette holonomy certification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .crossings import (
    CrossingConfig,
    RayCrossings,
    _integrate_step_metrics,
    detect_crossings_on_ray,
)
from .io import SlabData


@dataclass(frozen=True)
class HolonomyConfig:
    """Parameters for transverse ridge linking and plaquette holonomy certification."""

    perp_offsets_vx: tuple[float, ...] = (-8.0, -4.0, 0.0, 4.0, 8.0)
    z_offsets_vx: tuple[float, ...] = (0.0,)
    max_radial_shift_vx: float = 6.5
    bridge_cos_min: float = -0.20
    bridge_surf_min: float = 0.20
    bridge_dphi_max: float = 0.48
    min_normal_cos: float = 0.45
    min_zero_plaquettes: int = 1
    max_conflict_plaquettes: int = 0
    allow_majority_override: bool = True
    min_majority_zero: int = 2


@dataclass
class CertifiedSegment:
    """A contiguous sequence of crossings along a ray certified by holonomy."""

    ray_id: int
    origin_zyx: np.ndarray
    unit_dir_zyx: np.ndarray
    t_crossings: np.ndarray     # (L,) float64
    pts_zyx: np.ndarray         # (L, 3) float64
    step_support_zero: np.ndarray      # (L-1,) int32
    step_support_conflict: np.ndarray  # (L-1,) int32
    confidence: np.ndarray             # (L-1,) float32


@dataclass
class HolonomyResult:
    """Full bundle diagnostics and certified step mask for the center ray."""

    center_ray: RayCrossings
    bundle_rays: dict[tuple[int, int], RayCrossings]
    step_certified: np.ndarray
    step_zero_count: np.ndarray
    step_conflict_count: np.ndarray
    segments: list[CertifiedSegment]


def tangent_basis_zyx(unit_dir_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return orthonormal ``(t_perp_zyx, t_vert_zyx)`` spanning the plane normal to ``unit_dir_zyx``."""
    d = np.asarray(unit_dir_zyx, dtype=np.float64)
    if d.shape != (3,) or not np.isfinite(d).all():
        raise ValueError(f"unit_dir_zyx must be a finite (3,) vector, got {unit_dir_zyx!r}")
    d_norm = float(np.linalg.norm(d))
    if d_norm <= 1e-12:
        raise ValueError(f"unit_dir_zyx must be non-zero, got {unit_dir_zyx!r}")
    d = d / d_norm

    # In-plane transverse vector lies in XY (z = 0) whenever d has nonzero XY component
    xy_norm = float(np.hypot(d[1], d[2]))
    if xy_norm > 1e-6:
        t_perp = np.array([0.0, -d[2] / xy_norm, d[1] / xy_norm], dtype=np.float64)
    else:
        t_perp = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    t_vert = np.cross(d, t_perp)
    v_norm = float(np.linalg.norm(t_vert))
    if v_norm > 1e-6:
        t_vert /= v_norm
    else:
        t_vert = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if t_vert[0] < 0.0:
        t_vert = -t_vert
    return t_perp, t_vert


def link_transverse_crossings(
    slab: SlabData,
    ray_a: RayCrossings,
    ray_b: RayCrossings,
    cfg: HolonomyConfig,
) -> dict[int, int]:
    """Find mutual 1-to-1 same-sheet matches ``idx_a -> idx_b`` between adjacent parallel rays."""
    ka = len(ray_a.t_crossings)
    kb = len(ray_b.t_crossings)
    if ka == 0 or kb == 0:
        return {}

    pa_all = ray_a.pts_zyx  # (ka, 3)
    pb_all = ray_b.pts_zyx  # (kb, 3)
    disp_mat = pb_all[None, :, :] - pa_all[:, None, :]  # (ka, kb, 3)
    radial_shift_mat = np.abs(np.einsum("ijk,k->ij", disp_mat, ray_a.unit_dir_zyx))
    ii, jj = np.nonzero(radial_shift_mat <= cfg.max_radial_shift_vx)
    if len(ii) == 0:
        return {}

    pa_cand = pa_all[ii]               # (N, 3)
    pb_cand = pb_all[jj]               # (N, 3)
    disp_cand = disp_mat[ii, jj]       # (N, 3)
    rshift_cand = radial_shift_mat[ii, jj]
    n_cand = len(ii)

    # Batch sample 7 points along every candidate chord: (N, 7, 3)
    ts7 = np.linspace(0.0, 1.0, 7, dtype=np.float64)[None, :, None]
    chord7 = pa_cand[:, None, :] + ts7 * disp_cand[:, None, :]
    flat7 = chord7.reshape(-1, 3)

    in_bounds7 = slab.contains_working(flat7).reshape(n_cand, 7)
    keep_mask = np.all(in_bounds7, axis=1)
    if not np.any(keep_mask):
        return {}

    # Sample surface & cos only for in-bounds candidates
    idx_keep = np.flatnonzero(keep_mask)
    flat7_in = chord7[idx_keep].reshape(-1, 3)
    n_in = len(idx_keep)
    surf7 = slab.sample_surface(flat7_in).reshape(n_in, 7)
    cos7 = slab.sample_cos(flat7_in).reshape(n_in, 7)

    bridge_finite = np.isfinite(cos7).all(axis=1) & np.isfinite(surf7).all(axis=1)
    bridge_ok = (
        bridge_finite
        & (np.min(cos7, axis=1) >= cfg.bridge_cos_min)
        & ((np.mean(surf7, axis=1) >= cfg.bridge_surf_min) | (np.mean(cos7, axis=1) >= 0.25))
    )
    if not np.any(bridge_ok):
        return {}

    idx_keep = idx_keep[bridge_ok]
    n_in = len(idx_keep)

    # Batch endpoint normal consistency check
    ab_pts = np.concatenate([pa_cand[idx_keep], pb_cand[idx_keep]], axis=0)
    n_ab, n_val_ab = slab.sample_normal(ab_pts)
    n_a, n_b = n_ab[:n_in], n_ab[n_in:]
    va, vb = n_val_ab[:n_in], n_val_ab[n_in:]
    ncos = np.abs(np.sum(n_a * n_b, axis=1))
    norm_ok = (~(va & vb)) | (np.isfinite(ncos) & (ncos >= cfg.min_normal_cos))
    if not np.any(norm_ok):
        return {}

    idx_keep = idx_keep[norm_ok]
    n_in = len(idx_keep)

    # Batch projected grad_mag line integral along each surviving chord
    disp_rem = disp_cand[idx_keep]
    chord_lens = np.linalg.norm(disp_rem, axis=1)
    dphi_pen = np.zeros((n_in,), dtype=np.float64)
    final_ok = np.ones((n_in,), dtype=bool)

    nonzero_mask = chord_lens > 1e-3
    if np.any(nonzero_mask):
        nz_idx = np.flatnonzero(nonzero_mask)
        max_len = float(np.max(chord_lens[nz_idx]))
        n_steps = max(16, int(np.ceil(max_len * 4.0)))
        ts_int = (np.arange(n_steps, dtype=np.float64) + 0.5) / n_steps
        pts_int = (
            pa_cand[idx_keep[nz_idx], None, :]
            + ts_int[None, :, None] * disp_rem[nz_idx, None, :]
        )  # (M, n_steps, 3)
        m_cnt = len(nz_idx)
        flat_int = pts_int.reshape(-1, 3)
        dens_int, valid_int = slab.sample_grad_mag(flat_int)
        n_vecs_int, n_val_int = slab.sample_normal(flat_int)

        u_chords = disp_rem[nz_idx] / chord_lens[nz_idx, None]  # (M, 3)
        u_rep = np.repeat(u_chords, n_steps, axis=0)
        dots_int = np.where(n_val_int, np.abs(np.sum(n_vecs_int * u_rep, axis=1)), 1.0)

        gm_ok = np.all(valid_int.reshape(m_cnt, n_steps), axis=1)
        dphi_vals = np.mean((dens_int * dots_int).reshape(m_cnt, n_steps), axis=1) * chord_lens[nz_idx]

        bad_dphi = gm_ok & (dphi_vals > cfg.bridge_dphi_max)
        final_ok[nz_idx[bad_dphi]] = False
        dphi_pen[nz_idx] = np.where(gm_ok, dphi_vals, 0.0)

    idx_final = idx_keep[final_ok]
    if len(idx_final) == 0:
        return {}

    cost_matrix = np.full((ka, kb), np.inf, dtype=np.float64)
    cand_cost = rshift_cand[idx_final] + 2.0 * dphi_pen[final_ok]
    finite_cost = np.isfinite(cand_cost)
    if not np.any(finite_cost):
        return {}
    cost_matrix[ii[idx_final[finite_cost]], jj[idx_final[finite_cost]]] = cand_cost[finite_cost]

    # Enforce mutual nearest-neighbor 1-to-1 bijection
    matches: dict[int, int] = {}
    for i in range(ka):
        j_best = int(np.argmin(cost_matrix[i]))
        if not np.isfinite(cost_matrix[i, j_best]):
            continue
        i_best = int(np.argmin(cost_matrix[:, j_best]))
        if i_best == i:
            matches[i] = j_best
    return matches


def _evaluate_plaquettes_for_ray(
    center: RayCrossings,
    neighbors: list[RayCrossings],
    links_per_neighbor: list[dict[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Count zero-holonomy and conflicting elementary plaquettes per radial step."""
    n_steps = max(0, len(center.t_crossings) - 1)
    zero_counts = np.zeros((n_steps,), dtype=np.int32)
    conflict_counts = np.zeros((n_steps,), dtype=np.int32)

    for k in range(n_steps):
        if not center.step_valid[k]:
            continue
        for nb, links in zip(neighbors, links_per_neighbor):
            q0 = links.get(k)
            q1 = links.get(k + 1)

            if q0 is not None and q1 is not None:
                # Direct 4-cycle: center(k -> k+1) vs nb(q0 -> q1)
                if q1 == q0 + 1 and q0 < len(nb.step_valid) and nb.step_valid[q0]:
                    zero_counts[k] += 1
                else:
                    conflict_counts[k] += 1
                continue

            # Partial link check: did center skip a sheet (or nb split) across a wider bracket?
            if q0 is not None and q1 is None:
                # Look ahead to next linked crossing k2 > k + 1 on center
                conflict_found = False
                for k2 in range(k + 2, len(center.t_crossings)):
                    q2 = links.get(k2)
                    if q2 is not None:
                        if (q2 - q0) != (k2 - k):
                            conflict_found = True
                        break
                if conflict_found:
                    conflict_counts[k] += 1
                elif q0 + 1 < len(nb.t_crossings):
                    # q0 exists on nb and nb continues outward, yet k+1 failed to link!
                    conflict_counts[k] += 1
            elif q0 is None and q1 is not None:
                conflict_found = False
                for k0 in range(k - 1, -1, -1):
                    q_prev = links.get(k0)
                    if q_prev is not None:
                        if (q1 - q_prev) != (k + 1 - k0):
                            conflict_found = True
                        break
                if conflict_found:
                    conflict_counts[k] += 1
                elif q1 - 1 >= 0:
                    conflict_counts[k] += 1

    return zero_counts, conflict_counts


def extract_certified_segments(
    ray: RayCrossings,
    step_certified: np.ndarray,
    zero_counts: np.ndarray,
    conflict_counts: np.ndarray,
) -> list[CertifiedSegment]:
    """Split a ray's crossings into contiguous chains where every step is certified."""
    if len(ray.t_crossings) < 2 or len(step_certified) == 0:
        return []

    segments: list[CertifiedSegment] = []
    start: int | None = None
    for k, ok in enumerate(step_certified):
        if ok and start is None:
            start = k
        elif not ok and start is not None:
            end = k + 1  # inclusive of crossing k
            if end - start >= 2:
                zc = zero_counts[start : end - 1]
                cc = conflict_counts[start : end - 1]
                conf = (zc / np.maximum(zc + cc, 1)).astype(np.float32)
                segments.append(
                    CertifiedSegment(
                        ray_id=ray.ray_id,
                        origin_zyx=ray.origin_zyx.copy(),
                        unit_dir_zyx=ray.unit_dir_zyx.copy(),
                        t_crossings=ray.t_crossings[start:end].copy(),
                        pts_zyx=ray.pts_zyx[start:end].copy(),
                        step_support_zero=zc.copy(),
                        step_support_conflict=cc.copy(),
                        confidence=conf,
                    )
                )
            start = None

    if start is not None:
        end = len(ray.t_crossings)
        if end - start >= 2:
            zc = zero_counts[start : end - 1]
            cc = conflict_counts[start : end - 1]
            conf = (zc / np.maximum(zc + cc, 1)).astype(np.float32)
            segments.append(
                CertifiedSegment(
                    ray_id=ray.ray_id,
                    origin_zyx=ray.origin_zyx.copy(),
                    unit_dir_zyx=ray.unit_dir_zyx.copy(),
                    t_crossings=ray.t_crossings[start:end].copy(),
                    pts_zyx=ray.pts_zyx[start:end].copy(),
                    step_support_zero=zc.copy(),
                    step_support_conflict=cc.copy(),
                    confidence=conf,
                )
            )
    return segments


def certify_ray_with_holonomy(
    slab: SlabData,
    origin_zyx: np.ndarray,
    unit_dir_zyx: np.ndarray,
    t_max: float,
    *,
    ray_id: int = 0,
    crossing_cfg: CrossingConfig | None = None,
    holonomy_cfg: HolonomyConfig | None = None,
) -> HolonomyResult:
    """Cast a parallel 2D/3D ray bundle around a ray and certify steps by plaquette holonomy."""
    if crossing_cfg is None:
        crossing_cfg = CrossingConfig(mode="M3")
    if holonomy_cfg is None:
        holonomy_cfg = HolonomyConfig()

    origin_zyx = np.asarray(origin_zyx, dtype=np.float64)
    unit_dir_zyx = np.asarray(unit_dir_zyx, dtype=np.float64)
    unit_dir_zyx = unit_dir_zyx / max(float(np.linalg.norm(unit_dir_zyx)), 1e-12)
    t_perp, t_vert = tangent_basis_zyx(unit_dir_zyx)

    perp_offsets = holonomy_cfg.perp_offsets_vx
    z_offsets = holonomy_cfg.z_offsets_vx
    if 0.0 not in perp_offsets or 0.0 not in z_offsets:
        raise ValueError("perp_offsets_vx and z_offsets_vx must both contain 0.0")

    center_ip = perp_offsets.index(0.0)
    center_iz = z_offsets.index(0.0)

    bundle_rays: dict[tuple[int, int], RayCrossings] = {}
    for iz_idx, dz in enumerate(z_offsets):
        for ip_idx, dp in enumerate(perp_offsets):
            off_origin = origin_zyx + dp * t_perp + dz * t_vert
            rid = ray_id * 100 + iz_idx * len(perp_offsets) + ip_idx
            bundle_rays[(iz_idx, ip_idx)] = detect_crossings_on_ray(
                slab,
                off_origin,
                unit_dir_zyx,
                t_max,
                ray_id=rid,
                cfg=crossing_cfg,
            )

    center_ray = bundle_rays[(center_iz, center_ip)]

    # Direct neighbors of the center ray in the bundle lattice (plus 2-step transverse if 1-step missing)
    neighbor_keys: list[tuple[int, int]] = []
    for d_ip in (-1, 1):
        k = (center_iz, center_ip + d_ip)
        if k in bundle_rays:
            neighbor_keys.append(k)
    for d_iz in (-1, 1):
        k = (center_iz + d_iz, center_ip)
        if k in bundle_rays:
            neighbor_keys.append(k)

    neighbors = [bundle_rays[k] for k in neighbor_keys]
    links_list = [link_transverse_crossings(slab, center_ray, nb, holonomy_cfg) for nb in neighbors]

    zero_counts, conflict_counts = _evaluate_plaquettes_for_ray(center_ray, neighbors, links_list)

    # Also cross-check outer neighbors (ip +/- 1 vs ip +/- 2) to verify neighbor reliability if needed
    step_certified = np.zeros_like(center_ray.step_valid, dtype=bool)
    for k in range(len(step_certified)):
        if not center_ray.step_valid[k]:
            continue
        zc = int(zero_counts[k])
        cc = int(conflict_counts[k])
        if zc >= holonomy_cfg.min_zero_plaquettes and cc <= holonomy_cfg.max_conflict_plaquettes:
            step_certified[k] = True
        elif (
            holonomy_cfg.allow_majority_override
            and zc >= holonomy_cfg.min_majority_zero
            and zc >= 2 * cc
        ):
            step_certified[k] = True

    segments = extract_certified_segments(center_ray, step_certified, zero_counts, conflict_counts)
    return HolonomyResult(
        center_ray=center_ray,
        bundle_rays=bundle_rays,
        step_certified=step_certified,
        step_zero_count=zero_counts,
        step_conflict_count=conflict_counts,
        segments=segments,
    )


def certify_ray_grid_holonomy(
    slab: SlabData,
    ray_grid: dict[tuple[int, int], RayCrossings],
    cfg: HolonomyConfig | None = None,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, list[CertifiedSegment]]]:
    """Certify a full 2D/3D lattice ``(iz, ip) -> RayCrossings`` via 4-neighbor plaquette holonomy."""
    if cfg is None:
        cfg = HolonomyConfig()

    # Cache transverse links for each undirected adjacent pair
    pair_links: dict[tuple[tuple[int, int], tuple[int, int]], dict[int, int]] = {}
    for (iz, ip), ray_a in ray_grid.items():
        for d_iz, d_ip in ((0, 1), (1, 0)):
            key_b = (iz + d_iz, ip + d_ip)
            if key_b in ray_grid:
                ray_b = ray_grid[key_b]
                fwd = link_transverse_crossings(slab, ray_a, ray_b, cfg)
                rev = {v: k for k, v in fwd.items()}
                pair_links[((iz, ip), key_b)] = fwd
                pair_links[(key_b, (iz, ip))] = rev

    results: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, list[CertifiedSegment]]] = {}
    for key_a, ray_a in ray_grid.items():
        iz, ip = key_a
        nbs: list[RayCrossings] = []
        links: list[dict[int, int]] = []
        for d_iz, d_ip in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            key_b = (iz + d_iz, ip + d_ip)
            if key_b in ray_grid:
                nbs.append(ray_grid[key_b])
                links.append(pair_links[(key_a, key_b)])

        zc, cc = _evaluate_plaquettes_for_ray(ray_a, nbs, links)
        cert = np.zeros_like(ray_a.step_valid, dtype=bool)
        for k in range(len(cert)):
            if not ray_a.step_valid[k]:
                continue
            z_k, c_k = int(zc[k]), int(cc[k])
            if z_k >= cfg.min_zero_plaquettes and c_k <= cfg.max_conflict_plaquettes:
                cert[k] = True
            elif cfg.allow_majority_override and z_k >= cfg.min_majority_zero and z_k >= 2 * c_k:
                cert[k] = True
        segs = extract_certified_segments(ray_a, cert, zc, cc)
        results[key_a] = (cert, zc, cc, segs)
    return results
