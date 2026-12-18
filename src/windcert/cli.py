"""Production CLI for unguided multi-scroll holonomy-certified winding generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time
from typing import Literal

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

from .crossings import CrossingConfig, choose_outward_ray_direction, detect_crossings_on_ray
from .export import (
    export_relative_windings_json,
    export_winding_inference_crossings,
    verify_winding_inference_store,
)
from .holonomy import CertifiedSegment, HolonomyConfig, certify_ray_with_holonomy
from .io import ScrollReader, SlabData


SeedMode = Literal["grid", "radial"]


def _detect_scroll_xy_bbox(
    reader: ScrollReader,
    z_w: int,
    umb_yx: np.ndarray,
    *,
    pad_vx: int = 48,
) -> tuple[int, int, int, int, float]:
    """Find tight working-grid (y0, y1, x0, x1, r_max) for slice ``z_w`` using coarse grad_mag."""
    Z, Y, X = reader.working_shape_zyx
    gm_arr = reader._las_arrays["grad_mag"]
    factor = 2 ** (reader._las_scaledown["grad_mag"] - reader.working_scaledown)
    cz = int(np.clip(z_w // factor, 0, gm_arr.shape[0] - 1))
    gm_slice = np.asarray(gm_arr[cz, :, :], dtype=np.uint8)
    ys, xs = np.nonzero(gm_slice > 0)
    if len(ys) == 0:
        r_max = 1800.0
        y0 = max(0, int(umb_yx[0] - r_max))
        y1 = min(Y, int(umb_yx[0] + r_max))
        x0 = max(0, int(umb_yx[1] - r_max))
        x1 = min(X, int(umb_yx[1] + r_max))
        return y0, y1, x0, x1, r_max

    y0 = max(0, int(ys.min() * factor) - pad_vx)
    y1 = min(Y, int((ys.max() + 1) * factor) + pad_vx)
    x0 = max(0, int(xs.min() * factor) - pad_vx)
    x1 = min(X, int((xs.max() + 1) * factor) + pad_vx)
    r_max = float(
        max(
            np.hypot(y0 - umb_yx[0], x0 - umb_yx[1]),
            np.hypot(y0 - umb_yx[0], x1 - umb_yx[1]),
            np.hypot(y1 - umb_yx[0], x0 - umb_yx[1]),
            np.hypot(y1 - umb_yx[0], x1 - umb_yx[1]),
        )
    )
    return y0, y1, x0, x1, r_max


def _is_segment_outward(seg: CertifiedSegment, slab: SlabData, *, min_trend: float = -0.45) -> bool:
    """Verify a segment's radial trend satisfies ``winding_supervision.py`` outward check."""
    if len(seg.pts_zyx) < 2:
        return False
    p_first = seg.pts_zyx[0]
    p_last = seg.pts_zyx[-1]
    span = float(np.linalg.norm(p_last - p_first))
    if span < 1e-6:
        return False
    umb_first = np.asarray(slab.z_to_umbilicus_yx(p_first[0]), dtype=np.float64)
    umb_last = np.asarray(slab.z_to_umbilicus_yx(p_last[0]), dtype=np.float64)
    r_first = float(np.linalg.norm(p_first[1:] - umb_first))
    r_last = float(np.linalg.norm(p_last[1:] - umb_last))
    trend = (r_last - r_first) / span
    return trend >= min_trend


def _plot_slice_comparison(
    slab: SlabData,
    z_w: int,
    umb_yx: np.ndarray,
    m0_rays: list,
    m3_results: list,
    certified_segs: list[CertifiedSegment],
    out_path: Path,
) -> None:
    """Save side-by-side XY cross-section comparing M0 uncertified vs M3 WindCert + zoomed inset."""
    iz = int(np.clip(z_w - slab.z0_working, 0, slab.surface_prob.shape[0] - 1))
    surf_xy = slab.surface_prob[iz]
    extent = [slab.x0_working, slab.x1_working, slab.y1_working, slab.y0_working]

    max_plot_step_vx = 60.0
    phase_gated_segs: list[tuple[np.ndarray, np.ndarray]] = []
    holo_conflict_segs: list[tuple[np.ndarray, np.ndarray]] = []
    holo_conflict_mids: list[np.ndarray] = []

    for res in m3_results:
        ray = res.center_ray
        for k in range(len(res.step_certified)):
            if res.step_certified[k] or k + 1 >= len(ray.pts_zyx):
                continue
            p0, p1 = ray.pts_zyx[k], ray.pts_zyx[k + 1]
            if float(np.linalg.norm(p1 - p0)) > max_plot_step_vx:
                continue
            if ray.step_valid[k] and res.step_conflict_count[k] > 0:
                holo_conflict_segs.append((p0, p1))
                holo_conflict_mids.append(0.5 * (p0 + p1))
            else:
                phase_gated_segs.append((p0, p1))

    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), dpi=160, constrained_layout=True)

    sy, sx = surf_xy.shape
    stride = 2 if max(sy, sx) > 3000 else 1
    bg = surf_xy[::stride, ::stride]

    for ax in axes:
        ax.imshow(bg, cmap="gray_r", vmin=0.0, vmax=1.0, extent=extent, interpolation="nearest")
        ax.plot(umb_yx[1], umb_yx[0], "*", color="#ffd166", markersize=10, label="Umbilicus")

    # Collect XY line segments once for fast LineCollection rendering
    m0_lines: list[list[tuple[float, float]]] = []
    for ray in m0_rays:
        if len(ray.pts_zyx) < 2:
            continue
        for k in range(len(ray.pts_zyx) - 1):
            p0, p1 = ray.pts_zyx[k], ray.pts_zyx[k + 1]
            if float(np.linalg.norm(p1 - p0)) <= max_plot_step_vx:
                m0_lines.append([(float(p0[2]), float(p0[1])), (float(p1[2]), float(p1[1]))])

    phase_lines = [
        [(float(p0[2]), float(p0[1])), (float(p1[2]), float(p1[1]))]
        for p0, p1 in phase_gated_segs
    ]
    holo_lines = [
        [(float(p0[2]), float(p0[1])), (float(p1[2]), float(p1[1]))]
        for p0, p1 in holo_conflict_segs
    ]
    cert_lines = [
        [(float(pt[2]), float(pt[1])) for pt in seg.pts_zyx]
        for seg in certified_segs
        if len(seg.pts_zyx) >= 2
    ]

    # Left panel: LineCollections for M0, phase/normal gated, holonomy conflicts
    if m0_lines:
        axes[0].add_collection(
            LineCollection(m0_lines, colors="#4ea8de", linewidths=0.9, alpha=0.55, label="M0 baseline steps")
        )
    if phase_lines:
        axes[0].add_collection(
            LineCollection(phase_lines, colors="#f77f00", linewidths=1.4, alpha=0.85, label="Phase / normal gated")
        )
    if holo_lines:
        axes[0].add_collection(
            LineCollection(holo_lines, colors="#ef476f", linewidths=2.0, alpha=0.95, label="Holonomy conflict rejected")
        )

    # Right panel: LineCollection for M3 holonomy-certified green chains
    if cert_lines:
        axes[1].add_collection(
            LineCollection(cert_lines, colors="#06d6a0", linewidths=1.4, alpha=0.9, label="Certified segments")
        )

    # Center zoom inset on highest-density cluster of holonomy-rejected local conflicts
    if holo_conflict_mids:
        c_arr = np.asarray(holo_conflict_mids)
        dists = np.linalg.norm(c_arr[:, None, 1:] - c_arr[None, :, 1:], axis=-1)
        best_idx = int(np.argmax((dists <= 180.0).sum(axis=1)))
        cy, cx = float(c_arr[best_idx, 1]), float(c_arr[best_idx, 2])
    elif certified_segs:
        mid_seg = certified_segs[len(certified_segs) // 2]
        cy, cx = float(mid_seg.pts_zyx[0, 1]), float(mid_seg.pts_zyx[0, 2])
    else:
        cy, cx = float(umb_yx[0]), float(umb_yx[1] + 250.0)

    half_w = 220.0
    for ax_idx, ax in enumerate(axes):
        ax.set_title(
            f"{slab.scroll} (z={z_w}) — "
            + ("M0 Baseline + Rejected Steps" if ax_idx == 0 else "M3 WindCert Certified Chains"),
            fontsize=11,
        )
        ax.set_xlabel("x (working vx)")
        ax.set_ylabel("y (working vx)")
        ax.legend(loc="upper right", fontsize=8)

        rect = plt.Rectangle(
            (cx - half_w, cy - half_w),
            2 * half_w,
            2 * half_w,
            fill=False,
            edgecolor="#ffd166",
            linewidth=1.4,
            linestyle="--",
        )
        ax.add_patch(rect)
        iax = inset_axes(ax, width="34%", height="34%", loc="lower left", borderpad=1.2)
        iax.imshow(bg, cmap="gray_r", vmin=0.0, vmax=1.0, extent=extent, interpolation="nearest")
        if ax_idx == 0:
            if m0_lines:
                iax.add_collection(LineCollection(m0_lines, colors="#4ea8de", linewidths=0.9, alpha=0.65))
            if phase_lines:
                iax.add_collection(LineCollection(phase_lines, colors="#f77f00", linewidths=1.4))
            if holo_lines:
                iax.add_collection(LineCollection(holo_lines, colors="#ef476f", linewidths=2.2))
        else:
            if cert_lines:
                iax.add_collection(LineCollection(cert_lines, colors="#06d6a0", linewidths=1.35))
            in_pts = [
                (float(pt[2]), float(pt[1]))
                for seg in certified_segs
                for pt in seg.pts_zyx
                if abs(pt[1] - cy) <= half_w and abs(pt[2] - cx) <= half_w
            ]
            if in_pts:
                px, py = zip(*in_pts)
                iax.scatter(px, py, s=6, c="#06d6a0", zorder=3)
        iax.set_xlim(cx - half_w, cx + half_w)
        iax.set_ylim(cy + half_w, cy - half_w)
        iax.set_xticks([])
        iax.set_yticks([])
        for spine in iax.spines.values():
            spine.set_edgecolor("#ffd166")
            spine.set_linewidth(1.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_scroll_sweep(
    scroll: str,
    z_slices: list[int],
    *,
    seed_mode: SeedMode = "grid",
    grid_step: int = 180,
    ray_length: float = 180.0,
    num_angles: int = 180,
    r_min: float = 40.0,
    r_max_override: float | None = None,
    z_bundle: bool = False,
    out_dir: Path | str = "outputs/run",
    plot: bool = False,
    cache_root: Path | str = "data/cache",
) -> dict:
    """Run an unguided WindCert sweep (grid or radial seeding) over ``z_slices`` and export."""
    t_wall0 = time.perf_counter()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    reader = ScrollReader(scroll, cache_root=cache_root)
    cross_m0 = CrossingConfig(mode="M0")
    cross_m3 = CrossingConfig(mode="M3")
    holo_cfg = HolonomyConfig(z_offsets_vx=(-2.0, 0.0, 2.0) if z_bundle else (0.0,))

    all_segments: list[CertifiedSegment] = []
    m0_total_crossings = 0
    m0_total_steps = 0
    m3_raw_crossings = 0
    m3_local_valid_steps = 0
    m3_holonomy_certified_steps = 0
    m3_holonomy_rejected_steps = 0
    total_rays_cast = 0

    angles = np.linspace(0.0, 2.0 * np.pi, num_angles, endpoint=False)
    pad_z = 4 if z_bundle else 2

    for z_w in z_slices:
        umb_yx = np.asarray(reader.z_to_umbilicus_yx(float(z_w)), dtype=np.float64)
        y0, y1, x0, x1, r_auto = _detect_scroll_xy_bbox(reader, z_w, umb_yx)
        r_max = float(r_max_override) if r_max_override is not None else r_auto
        slab = reader.read_slab(z_w - pad_z, z_w + pad_z + 1, y0, y1, x0, x1)

        ray_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
        if seed_mode == "grid":
            ys = np.arange(y0 + 16, max(y0 + 17, y1 - 16), grid_step, dtype=np.float64)
            xs = np.arange(x0 + 16, max(x0 + 17, x1 - 16), grid_step, dtype=np.float64)
            yy, xx = np.meshgrid(ys, xs, indexing="ij")
            cand_zyx = np.stack(
                [np.full(yy.size, float(z_w)), yy.ravel(), xx.ravel()], axis=-1
            )
            _, gm_val = slab.sample_grad_mag(cand_zyx)
            n_vecs, n_val = slab.sample_normal(cand_zyx)
            keep = gm_val & n_val
            for idx in np.flatnonzero(keep):
                seed = cand_zyx[idx]
                radial_yx = seed[1:] - umb_yx
                r_dist = float(np.linalg.norm(radial_yx))
                if r_dist < r_min or r_dist > r_max:
                    continue
                r_hat = np.array([0.0, radial_yx[0] / r_dist, radial_yx[1] / r_dist], dtype=np.float64)
                n_vec = n_vecs[idx].astype(np.float64)
                if float(np.dot(n_vec, r_hat)) < 0.0:
                    n_vec = -n_vec
                if abs(float(np.dot(n_vec, r_hat))) < 0.15:
                    continue
                if abs(float(n_vec[0])) > 0.70:
                    continue
                # Project onto the XY slice plane when running a thin z-slab sweep so rays stay inside slab z-bounds
                xy_len = float(np.hypot(n_vec[1], n_vec[2]))
                if xy_len < 0.35:
                    continue
                u_dir = np.array([0.0, n_vec[1] / xy_len, n_vec[2] / xy_len], dtype=np.float64)
                origin = seed - 0.5 * float(ray_length) * u_dir
                ray_specs.append((origin, u_dir, float(ray_length)))
        elif seed_mode == "radial":
            for theta in angles:
                radial_dir = np.array([0.0, np.sin(theta), np.cos(theta)], dtype=np.float64)
                seed_zyx = np.array(
                    [float(z_w), umb_yx[0] + r_min * radial_dir[1], umb_yx[1] + r_min * radial_dir[2]],
                    dtype=np.float64,
                )
                if not bool(slab.contains_working(seed_zyx[None, :])[0]):
                    continue
                u_dir = choose_outward_ray_direction(slab, seed_zyx, use_lasagna_normal=True)
                ray_specs.append((seed_zyx, u_dir, max(0.0, r_max - r_min)))
        else:
            raise ValueError(f"Unsupported seed_mode {seed_mode!r}")

        slice_m0_rays = []
        slice_m3_results = []
        slice_cert_segs: list[CertifiedSegment] = []

        for r_idx, (origin, u_dir, t_max) in enumerate(ray_specs):
            m0_ray = detect_crossings_on_ray(
                slab, origin, u_dir, t_max, ray_id=total_rays_cast + r_idx, cfg=cross_m0
            )
            slice_m0_rays.append(m0_ray)
            m0_total_crossings += len(m0_ray.t_crossings)
            m0_total_steps += max(0, len(m0_ray.t_crossings) - 1)

            res = certify_ray_with_holonomy(
                slab,
                origin,
                u_dir,
                t_max,
                ray_id=total_rays_cast + r_idx,
                crossing_cfg=cross_m3,
                holonomy_cfg=holo_cfg,
            )
            slice_m3_results.append(res)
            m3_raw_crossings += len(res.center_ray.t_crossings)
            local_ok = res.center_ray.step_valid
            m3_local_valid_steps += int(local_ok.sum())
            m3_holonomy_certified_steps += int(res.step_certified.sum())
            m3_holonomy_rejected_steps += int((local_ok & ~res.step_certified).sum())
            for seg in res.segments:
                if _is_segment_outward(seg, slab):
                    slice_cert_segs.append(seg)
                    all_segments.append(seg)

        total_rays_cast += len(ray_specs)

        if plot:
            fig_path = out_root / "figures" / f"{reader.spec.name.lower()}_z{z_w}_compare.png"
            _plot_slice_comparison(
                slab, z_w, umb_yx, slice_m0_rays, slice_m3_results, slice_cert_segs, fig_path
            )

        print(
            f"  [{reader.spec.name}] z={z_w} ({seed_mode}): slab={slab.surface_prob.shape}, "
            f"rays={len(ray_specs)}, segs={len(slice_cert_segs)}",
            flush=True,
        )

    wic_dir = export_winding_inference_crossings(
        all_segments,
        out_root / "winding_inference_crossings",
        coordinate_scale_to_base=1.0,
        extra_metadata={
            "scroll": reader.spec.name,
            "z_slices_working": z_slices,
            "seed_mode": seed_mode,
            "coordinate_space": "working_fit_level",
            "working_voxel_um": reader.spec.voxel_size_working_um,
        },
    )
    rw_path = export_relative_windings_json(
        all_segments,
        out_root / "relative_windings.json",
        coordinate_scale=1.0,
    )
    verify_info = verify_winding_inference_store(wic_dir, z_to_umbilicus_yx=reader.z_to_umbilicus_yx)
    if verify_info["num_inward_rays"] != 0:
        raise RuntimeError(f"Expected 0 inward rays, got {verify_info['num_inward_rays']}")

    ru = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss_mb = round(float(ru.ru_maxrss) / (1024.0 * 1024.0), 1)
    summary = {
        "scroll": reader.spec.name,
        "working_voxel_um": reader.spec.voxel_size_working_um,
        "base_per_working_voxel": reader.base_per_working,
        "z_slices_working": z_slices,
        "seed_mode": seed_mode,
        "grid_step": grid_step if seed_mode == "grid" else None,
        "ray_length": ray_length if seed_mode == "grid" else None,
        "num_angles": num_angles if seed_mode == "radial" else None,
        "rays_cast": total_rays_cast,
        "z_bundle": z_bundle,
        "m0_total_crossings": m0_total_crossings,
        "m0_total_steps": m0_total_steps,
        "m3_raw_crossings": m3_raw_crossings,
        "m3_local_valid_steps": m3_local_valid_steps,
        "m3_holonomy_certified_steps": m3_holonomy_certified_steps,
        "m3_holonomy_rejected_steps": m3_holonomy_rejected_steps,
        "certified_segments": len(all_segments),
        "certified_crossings": verify_info["num_crossings"],
        "num_inward_rays": verify_info["num_inward_rays"],
        "export_fingerprint": verify_info["fingerprint"],
        "relative_windings_json": str(rw_path),
        "wall_seconds": round(time.perf_counter() - t_wall0, 2),
        "peak_rss_mb": peak_rss_mb,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate holonomy-certified relative-winding constraints from OME-Zarr."
    )
    parser.add_argument("--scroll", required=True, help="Scroll name (e.g. PHercParis4, PHerc0125, PHerc0332, PHerc0800)")
    parser.add_argument("--z-slices", default=None, help="Comma-separated working-grid z-slices")
    parser.add_argument("--z-start", type=int, default=None)
    parser.add_argument("--z-end", type=int, default=None)
    parser.add_argument("--z-step", type=int, default=500)
    parser.add_argument("--seed-mode", choices=["grid", "radial"], default="grid")
    parser.add_argument("--grid-step", type=int, default=180)
    parser.add_argument("--ray-length", type=float, default=180.0)
    parser.add_argument("--num-angles", type=int, default=180)
    parser.add_argument("--r-min", type=float, default=40.0)
    parser.add_argument("--r-max", type=float, default=None)
    parser.add_argument("--z-bundle", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--cache-root", default="data/cache")
    args = parser.parse_args()

    if args.z_slices:
        slices = [int(s.strip()) for s in args.z_slices.split(",") if s.strip()]
    elif args.z_start is not None and args.z_end is not None:
        slices = list(range(args.z_start, args.z_end + 1, args.z_step))
    else:
        raise ValueError("Specify either --z-slices or both --z-start and --z-end")

    summary = run_scroll_sweep(
        args.scroll,
        slices,
        seed_mode=args.seed_mode,
        grid_step=args.grid_step,
        ray_length=args.ray_length,
        num_angles=args.num_angles,
        r_min=args.r_min,
        r_max_override=args.r_max,
        z_bundle=args.z_bundle,
        out_dir=args.out,
        plot=args.plot,
        cache_root=args.cache_root,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
