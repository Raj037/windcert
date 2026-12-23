"""Ablation benchmark (M0-M3) and diagnostic visualization on PHercParis4 GT."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import resource
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .crossings import CrossingConfig, RayCrossings, detect_crossings_on_ray
from .export import (
    export_relative_windings_json,
    export_winding_inference_crossings,
    verify_winding_inference_store,
)
from .holonomy import CertifiedSegment, HolonomyConfig, certify_ray_with_holonomy
from .io import ScrollReader, SlabData


@dataclass
class ChordSpec:
    chain_id: str
    chain_name: str
    pts_zyx: np.ndarray     # (L, 3) float64
    winds: np.ndarray       # (L,) float64


def load_gt_chains(gt_path: Path) -> list[dict]:
    data = json.loads(gt_path.read_text())
    chains = []
    for cid, col in data["collections"].items():
        pts_dict = col["points"]
        if not pts_dict:
            continue
        keys = sorted(pts_dict.keys(), key=lambda k: int(k) if str(k).isdigit() else str(k))
        pts_xyz = np.array([pts_dict[k]["p"] for k in keys], dtype=np.float64).reshape(-1, 3)
        winds = np.array([pts_dict[k]["wind_a"] for k in keys], dtype=np.float64)
        chains.append(
            {
                "id": str(cid),
                "name": col.get("name", str(cid)),
                "pts_xyz": pts_xyz,
                "pts_zyx": pts_xyz[:, ::-1].copy(),
                "winds": winds,
                "z_mean": float(pts_xyz[:, 2].mean()),
            }
        )
    return chains


def split_chain_into_straight_chords(
    chain: dict,
    *,
    max_perp_dev_vx: float = 3.0,
) -> list[ChordSpec]:
    """Split a curved GT chain greedily into straight sub-chords (perp dev <= max_perp_dev_vx)."""
    pts_zyx = chain["pts_zyx"]
    winds = chain["winds"]
    n = len(pts_zyx)
    if n < 2:
        return []

    chords: list[ChordSpec] = []
    i = 0
    while i < n - 1:
        best_j = i + 1
        for j in range(i + 2, n):
            p0 = pts_zyx[i]
            p1 = pts_zyx[j]
            disp = p1 - p0
            seg_len = float(np.linalg.norm(disp))
            if seg_len < 1e-6:
                continue
            u = disp / seg_len
            rel = pts_zyx[i + 1 : j] - p0[None, :]
            proj = (rel @ u)[:, None] * u[None, :]
            perp = np.linalg.norm(rel - proj, axis=1)
            if float(perp.max()) <= max_perp_dev_vx:
                best_j = j
            else:
                break
        chords.append(
            ChordSpec(
                chain_id=chain["id"],
                chain_name=chain["name"],
                pts_zyx=pts_zyx[i : best_j + 1],
                winds=winds[i : best_j + 1],
            )
        )
        i = best_j
    return chords


def segments_from_ray(ray: RayCrossings) -> list[CertifiedSegment]:
    """Split a single ray's crossings at ``step_valid == False`` into segments."""
    if len(ray.t_crossings) < 2 or len(ray.step_valid) == 0:
        return []
    segments: list[CertifiedSegment] = []
    start: int | None = None
    for k, ok in enumerate(ray.step_valid):
        if ok and start is None:
            start = k
        elif not ok and start is not None:
            end = k + 1
            if end - start >= 2:
                n_s = end - start - 1
                segments.append(
                    CertifiedSegment(
                        ray_id=ray.ray_id,
                        origin_zyx=ray.origin_zyx.copy(),
                        unit_dir_zyx=ray.unit_dir_zyx.copy(),
                        t_crossings=ray.t_crossings[start:end].copy(),
                        pts_zyx=ray.pts_zyx[start:end].copy(),
                        step_support_zero=np.ones((n_s,), dtype=np.int32),
                        step_support_conflict=np.zeros((n_s,), dtype=np.int32),
                        confidence=np.ones((n_s,), dtype=np.float32),
                    )
                )
            start = None
    if start is not None:
        end = len(ray.t_crossings)
        if end - start >= 2:
            n_s = end - start - 1
            segments.append(
                CertifiedSegment(
                    ray_id=ray.ray_id,
                    origin_zyx=ray.origin_zyx.copy(),
                    unit_dir_zyx=ray.unit_dir_zyx.copy(),
                    t_crossings=ray.t_crossings[start:end].copy(),
                    pts_zyx=ray.pts_zyx[start:end].copy(),
                    step_support_zero=np.ones((n_s,), dtype=np.int32),
                    step_support_conflict=np.zeros((n_s,), dtype=np.int32),
                    confidence=np.ones((n_s,), dtype=np.float32),
                )
            )
    return segments


def match_gt_to_segments(
    gt_pts_zyx: np.ndarray,
    segments: list[CertifiedSegment],
    *,
    max_dist_vx: float = 3.5,
) -> dict[int, tuple[int, int]]:
    """Greedy 1-to-1 match: ``gt_idx -> (seg_idx, crossing_idx_in_seg)``."""
    flat_pts: list[tuple[int, int, np.ndarray]] = []
    for s_idx, seg in enumerate(segments):
        for c_idx, pt in enumerate(seg.pts_zyx):
            flat_pts.append((s_idx, c_idx, pt))
    if not flat_pts:
        return {}

    candidates: list[tuple[float, int, int]] = []
    for g_idx, g_pt in enumerate(gt_pts_zyx):
        for f_idx, (_, _, c_pt) in enumerate(flat_pts):
            d = float(np.linalg.norm(g_pt - c_pt))
            if d <= max_dist_vx:
                candidates.append((d, g_idx, f_idx))
    candidates.sort(key=lambda x: x[0])

    used_g: set[int] = set()
    used_f: set[int] = set()
    matches: dict[int, tuple[int, int]] = {}
    for _, g_idx, f_idx in candidates:
        if g_idx in used_g or f_idx in used_f:
            continue
        used_g.add(g_idx)
        used_f.add(f_idx)
        s_idx, c_idx, _ = flat_pts[f_idx]
        matches[g_idx] = (s_idx, c_idx)
    return matches


PARIS4_GT_BASE_URL = "https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4"


def ensure_phercparis4_gt(gt_dir: Path) -> tuple[Path, Path, Path]:
    """Ensure PHercParis4 GT JSONs and deterministic Z-split exist locally (auto-download if absent)."""
    gt_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("relative_windings.json", "umbilicus.json"):
        dst = gt_dir / fname
        if not dst.is_file():
            url = f"{PARIS4_GT_BASE_URL}/{fname}"
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            print(f"Downloading {url} -> {dst}...", flush=True)
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)

    gt_path = gt_dir / "relative_windings.json"
    umb_path = gt_dir / "umbilicus.json"
    split_path = gt_dir / "split.json"
    if not split_path.is_file():
        chains = load_gt_chains(gt_path)
        z_means = np.array([c["z_mean"] for c in chains], dtype=np.float64)
        z_split = float(np.quantile(z_means, 0.30))
        dev_ids = [c["id"] for c in chains if c["z_mean"] <= z_split]
        test_ids = [c["id"] for c in chains if c["z_mean"] > z_split]
        split_path.write_text(
            json.dumps(
                {
                    "z_split": z_split,
                    "dev_ids": dev_ids,
                    "test_ids": test_ids,
                },
                indent=2,
            )
        )
    return gt_path, umb_path, split_path


def score_mode_on_chords(
    records: list[tuple[ChordSpec, list[CertifiedSegment]]],
    *,
    match_tol_vx: float = 3.5,
) -> dict:
    """Compute consecutive, multi-wrap, coverage, sign-error, and segment-purity metrics.

    Note: under strict 1-to-1 crossing matching, consecutive ``dw=1`` matched pairs satisfy
    ``ca != cb => |pdw| >= 1``, so ``consecutive_dw1.skip_rate`` is ``0.0`` by construction
    (not a discriminator across modes). Use ``sign_error_rate`` and ``multi_wrap_dw2_10``
    skip/overcount rates to compare modes.
    """
    total_gt_consec = 0
    total_gt_multi = 0

    consec_eval = 0
    consec_exact = 0
    consec_skip = 0
    consec_over = 0
    consec_sign_err = 0

    multi_eval = 0
    multi_exact = 0
    multi_skip = 0
    multi_over = 0
    multi_sign_err = 0
    multi_abs_err: list[float] = []

    seg_with_2plus_gt = 0
    seg_all_exact = 0
    total_emitted_segments = 0
    total_emitted_steps = 0

    for chord, segs in records:
        winds = chord.winds
        m = len(winds)
        for a in range(m):
            for b in range(a + 1, m):
                gdw = round(abs(float(winds[b] - winds[a])))
                if gdw == 1:
                    total_gt_consec += 1
                elif 2 <= gdw <= 10:
                    total_gt_multi += 1

        total_emitted_segments += len(segs)
        total_emitted_steps += sum(max(0, len(s.pts_zyx) - 1) for s in segs)

        matches = match_gt_to_segments(chord.pts_zyx, segs, max_dist_vx=match_tol_vx)
        by_seg: dict[int, list[tuple[int, int]]] = {}
        for g_idx, (s_idx, c_idx) in matches.items():
            by_seg.setdefault(s_idx, []).append((g_idx, c_idx))

        for s_idx, pairs in by_seg.items():
            if len(pairs) < 2:
                continue
            pairs.sort(key=lambda x: x[0])
            seg_with_2plus_gt += 1
            seg_clean = True
            for i in range(len(pairs)):
                ga, ca = pairs[i]
                for j in range(i + 1, len(pairs)):
                    gb, cb = pairs[j]
                    gdw_signed = round(float(winds[gb] - winds[ga]))
                    pdw_signed = int(cb - ca)
                    gdw = abs(gdw_signed)
                    pdw = abs(pdw_signed)
                    same_sign = (gdw_signed > 0 and pdw_signed > 0) or (gdw_signed < 0 and pdw_signed < 0)
                    if gdw == 1:
                        consec_eval += 1
                        if not same_sign:
                            consec_sign_err += 1
                            seg_clean = False
                        elif pdw == 1:
                            consec_exact += 1
                        elif pdw < 1:
                            consec_skip += 1
                            seg_clean = False
                        else:
                            consec_over += 1
                            seg_clean = False
                    elif 2 <= gdw <= 10:
                        multi_eval += 1
                        multi_abs_err.append(abs(pdw_signed - gdw_signed))
                        if not same_sign:
                            multi_sign_err += 1
                            seg_clean = False
                        elif pdw == gdw:
                            multi_exact += 1
                        elif pdw < gdw:
                            multi_skip += 1
                            seg_clean = False
                        else:
                            multi_over += 1
                            seg_clean = False
            if seg_clean:
                seg_all_exact += 1

    def rate(num: int, den: int) -> float | None:
        return round(float(num) / float(den), 4) if den > 0 else None

    return {
        "emitted_segments": total_emitted_segments,
        "emitted_steps": total_emitted_steps,
        "consecutive_dw1": {
            "gt_total": total_gt_consec,
            "covered": consec_eval,
            "scored": consec_eval > 0,
            "coverage": rate(consec_eval, total_gt_consec),
            "exact_acc": rate(consec_exact, consec_eval),
            "skip_rate": rate(consec_skip, consec_eval),
            "overcount_rate": rate(consec_over, consec_eval),
            "sign_error_rate": rate(consec_sign_err, consec_eval),
        },
        "multi_wrap_dw2_10": {
            "gt_total": total_gt_multi,
            "covered": multi_eval,
            "scored": multi_eval > 0,
            "coverage": rate(multi_eval, total_gt_multi),
            "exact_acc": rate(multi_exact, multi_eval),
            "skip_rate": rate(multi_skip, multi_eval),
            "overcount_rate": rate(multi_over, multi_eval),
            "sign_error_rate": rate(multi_sign_err, multi_eval),
            "mae": round(float(np.mean(multi_abs_err)), 4) if multi_abs_err else None,
        },
        "segment_purity": {
            "evaluated_segments": seg_with_2plus_gt,
            "all_exact_segments": seg_all_exact,
            "scored": seg_with_2plus_gt > 0,
            "exact_segment_rate": rate(seg_all_exact, seg_with_2plus_gt),
        },
    }


def _plot_diagnostic(
    slab: SlabData,
    chord: ChordSpec,
    m0_segs: list[CertifiedSegment],
    m3_segs: list[CertifiedSegment],
    out_path: Path,
) -> None:
    """Save side-by-side XY diagnostic showing surface_m7 + cos with M0 vs M3 overlays."""
    z_mid = int(np.clip(round(float(chord.pts_zyx[:, 0].mean())), slab.z0_working, slab.z1_working - 1))
    iz = z_mid - slab.z0_working
    surf_xy = slab.surface_prob[iz]

    # Sample cos on the working XY grid for visual background
    yy, xx = np.meshgrid(
        np.arange(slab.y0_working, slab.y1_working, dtype=np.float64),
        np.arange(slab.x0_working, slab.x1_working, dtype=np.float64),
        indexing="ij",
    )
    pts_q = np.stack([np.full(yy.size, float(z_mid)), yy.ravel(), xx.ravel()], axis=-1)
    cos_xy = slab.sample_cos(pts_q).reshape(surf_xy.shape)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), dpi=160, constrained_layout=True)
    extent = [slab.x0_working, slab.x1_working, slab.y1_working, slab.y0_working]

    for ax, title, segs, color in (
        (axes[0], f"M0 Baseline (Single-Ray surface_m7) — {chord.chain_name}", m0_segs, "#ff6b6b"),
        (axes[1], f"M3 WindCert (Holonomy-Certified) — {chord.chain_name}", m3_segs, "#2ee59d"),
    ):
        ax.imshow(cos_xy, cmap="coolwarm", vmin=-1.0, vmax=1.0, alpha=0.55, extent=extent)
        ax.contour(
            np.arange(slab.x0_working, slab.x1_working),
            np.arange(slab.y0_working, slab.y1_working),
            surf_xy,
            levels=[0.5],
            colors=["#111111"],
            linewidths=0.7,
            alpha=0.8,
        )
        # GT chain points
        ax.plot(
            chord.pts_zyx[:, 2],
            chord.pts_zyx[:, 1],
            "o--",
            color="#ffd166",
            markersize=5,
            linewidth=1.2,
            label="GT relative_windings",
        )
        for idx, s in enumerate(segs):
            ax.plot(
                s.pts_zyx[:, 2],
                s.pts_zyx[:, 1],
                "s-",
                color=color,
                markersize=4,
                linewidth=2.0,
                label="Emitted chain" if idx == 0 else None,
            )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x (working vx, ~9.6 um)")
        ax.set_ylabel("y (working vx, ~9.6 um)")
        ax.legend(loc="upper right", fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_ablation(
    scroll: str,
    split: str,
    *,
    max_chains: int | None = None,
    z_bundle: bool = False,
) -> dict:
    root = Path(__file__).resolve().parents[2]
    gt_dir = root / "data" / "gt" / scroll
    if scroll == "PHercParis4":
        gt_path, umb_path, split_path = ensure_phercparis4_gt(gt_dir)
    else:
        gt_path = gt_dir / "relative_windings.json"
        umb_path = gt_dir / "umbilicus.json"
        split_path = gt_dir / "split.json"

    all_chains = load_gt_chains(gt_path)
    split_doc = json.loads(split_path.read_text())
    if split == "dev":
        target_ids = set(split_doc["dev_ids"])
    elif split == "test":
        target_ids = set(split_doc["test_ids"])
    elif split == "all":
        target_ids = {c["id"] for c in all_chains}
    else:
        raise ValueError(f"Unsupported split {split!r}")

    chains = [c for c in all_chains if c["id"] in target_ids]
    chains.sort(key=lambda c: c["z_mean"])
    if max_chains is not None:
        chains = chains[:max_chains]

    use_local_umb = umb_path.is_file()
    reader = ScrollReader(
        scroll,
        cache_root=root / "data" / "cache",
        local_umbilicus_path=umb_path if use_local_umb else None,
        local_umbilicus_is_working_scale=use_local_umb,
    )

    modes = ("M0", "M1", "M2", "M3")
    records: dict[str, list[tuple[ChordSpec, list[CertifiedSegment]]]] = {m: [] for m in modes}
    timings: dict[str, float] = {m: 0.0 for m in modes}
    holo_cfg = HolonomyConfig(z_offsets_vx=(-2.0, 0.0, 2.0) if z_bundle else (0.0,))

    all_chords: list[tuple[dict, list[ChordSpec]]] = []
    n_chords = 0
    for ch in chains:
        chords = split_chain_into_straight_chords(ch, max_perp_dev_vx=3.0)
        if chords:
            all_chords.append((ch, chords))
            n_chords += len(chords)

    print(f"Evaluating {scroll} split={split}: {len(all_chords)} chains -> {n_chords} straight chords")

    plotted = 0
    t_wall0 = time.perf_counter()

    for idx_ch, (ch, chords) in enumerate(all_chords, 1):
        pts = ch["pts_zyx"]
        pad_xy = 16
        pad_z = 6
        z_span_chain = float(pts[:, 0].max() - pts[:, 0].min())
        shared_slab = None
        if z_span_chain <= 16.0:
            z0 = int(np.floor(pts[:, 0].min())) - pad_z
            z1 = int(np.ceil(pts[:, 0].max())) + pad_z + 1
            y0 = int(np.floor(pts[:, 1].min())) - pad_xy
            y1 = int(np.ceil(pts[:, 1].max())) + pad_xy + 1
            x0 = int(np.floor(pts[:, 2].min())) - pad_xy
            x1 = int(np.ceil(pts[:, 2].max())) + pad_xy + 1
            shared_slab = reader.read_slab(z0, z1, y0, y1, x0, x1)

        for chord in chords:
            if shared_slab is not None:
                slab = shared_slab
            else:
                cpts = chord.pts_zyx
                slab = reader.read_slab(
                    int(np.floor(cpts[:, 0].min())) - pad_z,
                    int(np.ceil(cpts[:, 0].max())) + pad_z + 1,
                    int(np.floor(cpts[:, 1].min())) - pad_xy,
                    int(np.ceil(cpts[:, 1].max())) + pad_xy + 1,
                    int(np.floor(cpts[:, 2].min())) - pad_xy,
                    int(np.ceil(cpts[:, 2].max())) + pad_xy + 1,
                )
            p_start = chord.pts_zyx[0]
            p_end = chord.pts_zyx[-1]
            # Orient ray outward from umbilicus so crossing_level counts outward wraps
            umb0 = np.asarray(slab.z_to_umbilicus_yx(p_start[0]), dtype=np.float64)
            umb1 = np.asarray(slab.z_to_umbilicus_yx(p_end[0]), dtype=np.float64)
            r0 = float(np.linalg.norm(p_start[1:] - umb0))
            r1 = float(np.linalg.norm(p_end[1:] - umb1))
            if r1 < r0:
                p_start, p_end = p_end, p_start

            disp = p_end - p_start
            chord_len = float(np.linalg.norm(disp))
            if chord_len < 2.0:
                continue
            u_dir = disp / chord_len
            origin = p_start - 4.0 * u_dir
            t_max = chord_len + 8.0

            per_chord_segs: dict[str, list[CertifiedSegment]] = {}
            for mode in ("M0", "M1", "M2"):
                t0 = time.perf_counter()
                ray = detect_crossings_on_ray(
                    slab, origin, u_dir, t_max, ray_id=len(records[mode]), cfg=CrossingConfig(mode=mode)
                )
                segs = segments_from_ray(ray)
                timings[mode] += time.perf_counter() - t0
                records[mode].append((chord, segs))
                per_chord_segs[mode] = segs

            t0 = time.perf_counter()
            res = certify_ray_with_holonomy(
                slab,
                origin,
                u_dir,
                t_max,
                ray_id=len(records["M3"]),
                crossing_cfg=CrossingConfig(mode="M3"),
                holonomy_cfg=holo_cfg,
            )
            timings["M3"] += time.perf_counter() - t0
            records["M3"].append((chord, res.segments))
            per_chord_segs["M3"] = res.segments

            # Save up to 3 diagnostic plots for planar chains where M3 improves or splits M0
            m0_steps = sum(max(0, len(s.pts_zyx) - 1) for s in per_chord_segs["M0"])
            m3_steps = sum(max(0, len(s.pts_zyx) - 1) for s in per_chord_segs["M3"])
            if (
                plotted < 3
                and len(chord.pts_zyx) >= 5
                and (slab.z1_working - slab.z0_working) <= 20
                and (m0_steps != m3_steps or len(per_chord_segs["M3"]) != len(per_chord_segs["M0"]))
            ):
                fig_path = root / "outputs" / "figures" / f"{scroll.lower()}_{split}_compare_{plotted + 1}.png"
                _plot_diagnostic(slab, chord, per_chord_segs["M0"], per_chord_segs["M3"], fig_path)
                plotted += 1

        if idx_ch % 15 == 0 or idx_ch == len(all_chords):
            print(f"  processed {idx_ch}/{len(all_chords)} chains ({time.perf_counter() - t_wall0:.1f}s)", flush=True)

    # Verify M3 export contracts on the evaluated segments
    m3_all_segs = [s for _, segs in records["M3"] for s in segs]
    export_dir = root / "outputs" / f"eval_{scroll.lower()}_{split}"
    wic_dir = export_winding_inference_crossings(
        m3_all_segs,
        export_dir / "winding_inference_crossings",
        coordinate_scale_to_base=1.0,
    )
    rw_json = export_relative_windings_json(
        m3_all_segs,
        export_dir / "relative_windings.json",
        coordinate_scale=1.0,
    )
    verify_info = verify_winding_inference_store(wic_dir, z_to_umbilicus_yx=reader.z_to_umbilicus_yx)

    ru = resource.getrusage(resource.RUSAGE_SELF)
    # macOS ru_maxrss is in bytes
    peak_rss_mb = round(float(ru.ru_maxrss) / (1024.0 * 1024.0), 1)

    summary = {
        "scroll": scroll,
        "split": split,
        "chains_evaluated": len(all_chords),
        "chords_evaluated": n_chords,
        "total_wall_seconds": round(time.perf_counter() - t_wall0, 2),
        "peak_rss_mb": peak_rss_mb,
        "modes": {},
        "export_verification": {
            **verify_info,
            "relative_windings_json": str(rw_json),
        },
    }
    for mode in modes:
        m_stats = score_mode_on_chords(records[mode])
        m_stats["algo_seconds"] = round(timings[mode], 3)
        summary["modes"][mode] = m_stats

    out_json = root / "outputs" / f"{scroll.lower()}_ablation_{split}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    return summary


def print_summary_table(summary: dict) -> None:
    print(f"\n=== ABLATION SUMMARY ({summary['scroll']} | split={summary['split']}) ===")
    print(
        f"Chains: {summary['chains_evaluated']} | Chords: {summary['chords_evaluated']} | "
        f"Wall: {summary['total_wall_seconds']}s | Peak RSS: {summary['peak_rss_mb']} MB"
    )
    print(
        f"Export verify: rays={summary['export_verification']['num_rays']}, "
        f"crossings={summary['export_verification']['num_crossings']}, "
        f"inward_rays={summary['export_verification']['num_inward_rays']}"
    )
    header = (
        f"{'Mode':<5} {'Segs':>5} {'dw=1 Cov':>9} {'dw=1 Acc':>9} {'dw=1 Skip':>10} "
        f"{'dw2-10 Cov':>10} {'dw2-10 Acc':>10} {'dw2-10 Skip':>11} {'MAE':>6} {'SegPure':>8}"
    )
    print(header)
    print("-" * len(header))
    def _fmt_pct(val: float | None, width: int) -> str:
        return f"{'N/A':>{width}}" if val is None else f"{val * 100:>{width - 1}.1f}%"

    def _fmt_num(val: float | None, width: int) -> str:
        return f"{'N/A':>{width}}" if val is None else f"{val:>{width}.3f}"

    for mode, m in summary["modes"].items():
        c1 = m["consecutive_dw1"]
        cm = m["multi_wrap_dw2_10"]
        sp = m["segment_purity"]
        print(
            f"{mode:<5} {m['emitted_segments']:>5} "
            f"{_fmt_pct(c1['coverage'], 9)} {_fmt_pct(c1['exact_acc'], 9)} {_fmt_pct(c1['skip_rate'], 10)} "
            f"{_fmt_pct(cm['coverage'], 10)} {_fmt_pct(cm['exact_acc'], 10)} {_fmt_pct(cm['skip_rate'], 11)} "
            f"{_fmt_num(cm['mae'], 6)} {_fmt_pct(sp['exact_segment_rate'], 8)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WindCert ablation benchmark.")
    parser.add_argument("--scroll", default="PHercParis4")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--max-chains", type=int, default=None)
    parser.add_argument("--z-bundle", action="store_true")
    args = parser.parse_args()

    summary = run_ablation(
        args.scroll,
        args.split,
        max_chains=args.max_chains,
        z_bundle=args.z_bundle,
    )
    print_summary_table(summary)


if __name__ == "__main__":
    main()
