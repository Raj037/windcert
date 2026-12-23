"""Certify existing neural winding_inference_crossings stores with multi-cue + plaquette holonomy."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import resource
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np
import s3fs

from .cli import _is_segment_outward
from .crossings import CrossingConfig, RayCrossings, _integrate_step_metrics, detect_crossings_on_ray
from .eval import (
    ChordSpec,
    ensure_phercparis4_gt,
    load_gt_chains,
    match_gt_to_segments,
    score_mode_on_chords,
    split_chain_into_straight_chords,
)
from .export import (
    ARTIFACT_TYPE,
    FORMAT_VERSION,
    export_relative_windings_json,
    export_winding_inference_crossings,
    ray_orientation,
    verify_winding_inference_store,
)
from .holonomy import (
    CertifiedSegment,
    HolonomyConfig,
    _evaluate_plaquettes_for_ray,
    extract_certified_segments,
    link_transverse_crossings,
    tangent_basis_zyx,
)
from .io import ScrollReader, SlabData, peak_rss_mb


OFFICIAL_PARIS4_WI_S3 = (
    "vesuvius-challenge-open-data/PHercParis4/representations/spiral/"
    "20260411134726-spiral-dataset-20261019084150/winding_inference"
)


@dataclass
class LoadedCrossingStore:
    """In-memory arrays from a ``winding_inference_crossings`` v1 store."""

    manifest: dict
    origin_zyx: np.ndarray        # (N, 3) float32
    step_zyx: np.ndarray          # (N, 3) float32
    crossing_t: np.ndarray        # (M,) float32
    crossing_level: np.ndarray    # (M,) int32
    seed_winding: np.ndarray      # (N,) int16
    crossing_offsets: np.ndarray  # (N+1,) int64


def download_official_paris4_store(cache_dir: Path | str) -> Path:
    """Download/cache official S3 PHercParis4 ``winding_inference`` shards locally."""
    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    fs = s3fs.S3FileSystem(anon=True)

    manifest_path = out / "manifest.json"
    if not manifest_path.is_file():
        raw = fs.cat_file(f"{OFFICIAL_PARIS4_WI_S3}/manifest.json").decode("utf-8")
        manifest_path.write_text(raw)
    manifest = json.loads(manifest_path.read_text())

    for shard in manifest["shards"]:
        sname = shard["name"]
        sdir = out / sname
        sdir.mkdir(parents=True, exist_ok=True)
        missing_s3: list[str] = []
        missing_local: list[Path] = []
        for desc in shard["arrays"].values():
            fn = desc["file"]
            lp = sdir / fn
            if not lp.is_file():
                missing_s3.append(f"{OFFICIAL_PARIS4_WI_S3}/{sname}/{fn}")
                missing_local.append(lp)
        if missing_s3:
            print(f"  Caching official {sname} ({len(missing_s3)} arrays)...", flush=True)
            fetched = fs.cat(missing_s3)
            for s3_p, lp in zip(missing_s3, missing_local):
                tmp = lp.with_name(f"{lp.name}.tmp")
                tmp.write_bytes(fetched[s3_p])
                tmp.replace(lp)
    return out


def load_winding_inference_store(
    store_dir: Path | str,
    *,
    max_shards: int | None = None,
) -> LoadedCrossingStore:
    """Load a local ``winding_inference_crossings`` v1 directory."""
    root = Path(store_dir)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("artifact_type") != ARTIFACT_TYPE or int(manifest.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError(f"Invalid winding_inference_crossings manifest in {root}")

    origins, steps, ts, lvls, seeds = [], [], [], [], []
    offsets = [np.array([0], dtype=np.int64)]
    base = 0
    shards = manifest["shards"][:max_shards] if max_shards is not None else manifest["shards"]
    for shard in shards:
        sroot = root / shard["name"]
        arrays = shard["arrays"]
        orig = np.load(sroot / arrays["ray_origin_zyx"]["file"], allow_pickle=False)
        stp = np.load(sroot / arrays["ray_step_zyx"]["file"], allow_pickle=False)
        ct = np.load(sroot / arrays["crossing_t"]["file"], allow_pickle=False)
        cl = np.load(sroot / arrays["crossing_level"]["file"], allow_pickle=False).astype(np.int32)
        sw = np.load(sroot / arrays["seed_winding"]["file"], allow_pickle=False)
        loc_off = np.load(sroot / arrays["crossing_offsets"]["file"], allow_pickle=False).astype(np.int64)
        origins.append(orig)
        steps.append(stp)
        ts.append(ct)
        lvls.append(cl)
        seeds.append(sw)
        offsets.append(loc_off[1:] + base)
        base += int(loc_off[-1])

    return LoadedCrossingStore(
        manifest=manifest,
        origin_zyx=np.concatenate(origins) if origins else np.empty((0, 3), dtype=np.float32),
        step_zyx=np.concatenate(steps) if steps else np.empty((0, 3), dtype=np.float32),
        crossing_t=np.concatenate(ts) if ts else np.empty((0,), dtype=np.float32),
        crossing_level=np.concatenate(lvls) if lvls else np.empty((0,), dtype=np.int32),
        seed_winding=np.concatenate(seeds) if seeds else np.empty((0,), dtype=np.int16),
        crossing_offsets=np.concatenate(offsets),
    )


def certify_external_ray_in_slab(
    slab: SlabData,
    origin_zyx: np.ndarray,
    step_zyx: np.ndarray,
    t_crossings: np.ndarray,
    crossing_level: np.ndarray,
    *,
    ray_id: int = 0,
    orient_sign: float = 1.0,
    crossing_cfg: CrossingConfig | None = None,
    holonomy_cfg: HolonomyConfig | None = None,
) -> tuple[list[CertifiedSegment], dict]:
    """Certify a single external neural ray against local cues + 2D plaquette holonomy."""
    if crossing_cfg is None:
        crossing_cfg = CrossingConfig(mode="M3")
    if holonomy_cfg is None:
        holonomy_cfg = HolonomyConfig(perp_offsets_vx=(-4.0, 0.0, 4.0))

    if len(t_crossings) < 2:
        return [], {"raw_steps": 0, "local_valid_steps": 0, "certified_steps": 0, "holo_rejected": 0}

    origin = np.asarray(origin_zyx, dtype=np.float64)
    step = np.asarray(step_zyx, dtype=np.float64)
    step_norm = float(np.linalg.norm(step))
    if step_norm < 1e-8:
        return [], {"raw_steps": 0, "local_valid_steps": 0, "certified_steps": 0, "holo_rejected": 0}

    # Normalize step to unit length and scale t_crossings into voxel distance
    u_dir = step / step_norm
    ts = np.asarray(t_crossings, dtype=np.float64) * step_norm
    lvls = np.asarray(crossing_level, dtype=np.int64)

    # Canonicalize inward rays to outward along -u_dir so segments remain strictly outward
    if orient_sign < 0.0:
        u_dir = -u_dir
        ts = -ts[::-1]
        lvls = -lvls[::-1]

    # Ensure ts sorted ascending
    order = np.argsort(ts)
    ts = ts[order]
    lvls = lvls[order]

    pts_zyx = origin[None, :] + ts[:, None] * u_dir[None, :]
    in_b = slab.contains_working(pts_zyx)
    if not np.all(in_b):
        # Trim to contiguous in-bounds span if possible, else keep in-bounds crossings
        idx_in = np.flatnonzero(in_b)
        if len(idx_in) < 2:
            return [], {"raw_steps": max(0, len(ts) - 1), "local_valid_steps": 0, "certified_steps": 0, "holo_rejected": 0}
        ts = ts[idx_in]
        lvls = lvls[idx_in]
        pts_zyx = pts_zyx[idx_in]

    # Shift origin so first crossing sits at t = 4.0 and t_max covers through last + 4.0
    t0 = float(ts[0])
    shifted_origin = origin + (t0 - 4.0) * u_dir
    ts_rel = ts - (t0 - 4.0)
    t_max = float(ts_rel[-1]) + 4.0

    n_steps = len(ts_rel) - 1
    step_valid = np.zeros((n_steps,), dtype=bool)
    step_dphi = np.zeros((n_steps,), dtype=np.float32)
    step_cos_min = np.zeros((n_steps,), dtype=np.float32)
    step_ndot = np.zeros((n_steps,), dtype=np.float32)

    for k in range(n_steps):
        if (lvls[k + 1] - lvls[k]) != 1:
            continue
        dphi, gm_ok, cos_min, mdot = _integrate_step_metrics(slab, pts_zyx[k], pts_zyx[k + 1], u_dir)
        step_dphi[k] = np.float32(dphi)
        step_cos_min[k] = np.float32(cos_min)
        step_ndot[k] = np.float32(mdot)
        if (
            gm_ok
            and np.isfinite(dphi)
            and crossing_cfg.dphi_min <= dphi <= crossing_cfg.dphi_max
            and cos_min <= crossing_cfg.cos_trough_max
            and mdot >= crossing_cfg.min_normal_dot
        ):
            step_valid[k] = True

    ext_ray = RayCrossings(
        ray_id=ray_id,
        origin_zyx=shifted_origin,
        unit_dir_zyx=u_dir,
        t_crossings=ts_rel,
        pts_zyx=pts_zyx,
        peak_scores=np.ones((len(ts_rel),), dtype=np.float32),
        peak_cos=slab.sample_cos(pts_zyx).astype(np.float32),
        step_valid=step_valid,
        step_dphi=step_dphi,
        step_cos_min=step_cos_min,
        step_normal_dot=step_ndot,
    )

    if not np.any(step_valid):
        return [], {
            "raw_steps": n_steps,
            "local_valid_steps": 0,
            "certified_steps": 0,
            "holo_rejected": 0,
        }

    # Cast parallel surface+lasagna offset rays around shifted_origin and check plaquette holonomy
    t_perp, _ = tangent_basis_zyx(u_dir)
    neighbors: list[RayCrossings] = []
    for dp in holonomy_cfg.perp_offsets_vx:
        if dp == 0.0:
            continue
        nb_ray = detect_crossings_on_ray(
            slab,
            shifted_origin + dp * t_perp,
            u_dir,
            t_max,
            ray_id=ray_id * 10 + (1 if dp < 0 else 2),
            cfg=crossing_cfg,
        )
        neighbors.append(nb_ray)

    links_list = [link_transverse_crossings(slab, ext_ray, nb, holonomy_cfg) for nb in neighbors]
    zc, cc = _evaluate_plaquettes_for_ray(ext_ray, neighbors, links_list)

    step_cert = np.zeros((n_steps,), dtype=bool)
    for k in range(n_steps):
        if not step_valid[k]:
            continue
        if zc[k] >= holonomy_cfg.min_zero_plaquettes and cc[k] <= holonomy_cfg.max_conflict_plaquettes:
            step_cert[k] = True
        elif holonomy_cfg.allow_majority_override and zc[k] >= holonomy_cfg.min_majority_zero and zc[k] >= 2 * cc[k]:
            step_cert[k] = True

    segs = extract_certified_segments(ext_ray, step_cert, zc, cc)
    stats = {
        "raw_steps": n_steps,
        "local_valid_steps": int(step_valid.sum()),
        "certified_steps": int(step_cert.sum()),
        "holo_rejected": int((step_valid & ~step_cert).sum()),
    }
    return segs, stats


def _raw_store_ray_to_segment(
    origin_zyx: np.ndarray,
    step_zyx: np.ndarray,
    t_crossings: np.ndarray,
    crossing_level: np.ndarray,
    ray_id: int,
) -> list[CertifiedSegment]:
    """Convert a raw official neural ray into segments (splitting only if level step != 1)."""
    if len(t_crossings) < 2:
        return []
    step = np.asarray(step_zyx, dtype=np.float64)
    sn = float(np.linalg.norm(step))
    if sn < 1e-8:
        return []
    u_dir = step / sn
    ts = np.asarray(t_crossings, dtype=np.float64) * sn
    lvls = np.asarray(crossing_level, dtype=np.int64)
    pts = np.asarray(origin_zyx, dtype=np.float64)[None, :] + ts[:, None] * u_dir[None, :]

    segs: list[CertifiedSegment] = []
    start = 0
    for k in range(len(ts) - 1):
        if abs(int(lvls[k + 1] - lvls[k])) != 1:
            if k + 1 - start >= 2:
                n_s = k - start
                segs.append(
                    CertifiedSegment(
                        ray_id=ray_id,
                        origin_zyx=np.asarray(origin_zyx, dtype=np.float64),
                        unit_dir_zyx=u_dir,
                        t_crossings=ts[start : k + 1],
                        pts_zyx=pts[start : k + 1],
                        step_support_zero=np.ones((n_s,), dtype=np.int32),
                        step_support_conflict=np.zeros((n_s,), dtype=np.int32),
                        confidence=np.ones((n_s,), dtype=np.float32),
                    )
                )
            start = k + 1
    if len(ts) - start >= 2:
        n_s = len(ts) - 1 - start
        segs.append(
            CertifiedSegment(
                ray_id=ray_id,
                origin_zyx=np.asarray(origin_zyx, dtype=np.float64),
                unit_dir_zyx=u_dir,
                t_crossings=ts[start:],
                pts_zyx=pts[start:],
                step_support_zero=np.ones((n_s,), dtype=np.int32),
                step_support_conflict=np.zeros((n_s,), dtype=np.int32),
                confidence=np.ones((n_s,), dtype=np.float32),
            )
        )
    return segs


def _ray_hits_chord_box(
    p_first: np.ndarray,
    p_last: np.ndarray,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
) -> bool:
    """Fast segment-AABB intersection check."""
    r_lo = np.minimum(p_first, p_last)
    r_hi = np.maximum(p_first, p_last)
    return bool(np.all(r_hi >= box_lo) and np.all(r_lo <= box_hi))


def benchmark_vs_official_paris4(
    *,
    max_rays_per_chord: int = 8,
    audit_z: int = 11500,
    audit_max_rays: int = 400,
) -> dict:
    """Head-to-head benchmark on PHercParis4 held-out test chains + z=11500 unguided audit."""
    root = Path(__file__).resolve().parents[2]
    gt_dir = root / "data" / "gt" / "PHercParis4"
    ensure_phercparis4_gt(gt_dir)
    official_cache = root / "data" / "cache" / "PHercParis4" / "official_winding_inference"
    download_official_paris4_store(official_cache)

    print("Loading official PHercParis4 winding_inference store...", flush=True)
    store = load_winding_inference_store(official_cache)
    reader = ScrollReader(
        "PHercParis4",
        cache_root=root / "data" / "cache",
        local_umbilicus_path=gt_dir / "umbilicus.json",
        local_umbilicus_is_working_scale=True,
    )
    orient_all = ray_orientation(
        store.origin_zyx,
        store.step_zyx,
        store.crossing_t,
        store.crossing_offsets,
        reader.z_to_umbilicus_yx,
    )

    valid_len = (store.crossing_offsets[1:] - store.crossing_offsets[:-1]) >= 2
    first_idx = store.crossing_offsets[:-1]
    last_idx = np.maximum(first_idx, store.crossing_offsets[1:] - 1)
    safe_first = np.where(valid_len, first_idx, 0)
    safe_last = np.where(valid_len, last_idx, 0)
    if len(store.crossing_t) > 0:
        p_first_all = store.origin_zyx + store.crossing_t[safe_first, None] * store.step_zyx
        p_last_all = store.origin_zyx + store.crossing_t[safe_last, None] * store.step_zyx
    else:
        p_first_all = np.zeros_like(store.origin_zyx)
        p_last_all = np.zeros_like(store.origin_zyx)

    # 1) Held-out TEST GT chains evaluation
    all_chains = load_gt_chains(gt_dir / "relative_windings.json")
    split_doc = json.loads((gt_dir / "split.json").read_text())
    test_ids = set(split_doc["test_ids"])
    test_chains = sorted([c for c in all_chains if c["id"] in test_ids], key=lambda c: c["z_mean"])

    official_raw_records: list[tuple[ChordSpec, list[CertifiedSegment]]] = []
    official_cert_records: list[tuple[ChordSpec, list[CertifiedSegment]]] = []
    audit_stats = {"raw_steps": 0, "local_valid_steps": 0, "certified_steps": 0, "holo_rejected": 0, "rays_matched": 0, "inward_rays_matched": 0}

    t0 = time.perf_counter()
    for idx_ch, ch in enumerate(test_chains, 1):
        chords = split_chain_into_straight_chords(ch, max_perp_dev_vx=3.0)
        if not chords:
            continue
        pts = ch["pts_zyx"]
        pad_xy, pad_z = 16, 6
        z0 = int(np.floor(pts[:, 0].min())) - pad_z
        z1 = int(np.ceil(pts[:, 0].max())) + pad_z + 1
        y0 = int(np.floor(pts[:, 1].min())) - pad_xy
        y1 = int(np.ceil(pts[:, 1].max())) + pad_xy + 1
        x0 = int(np.floor(pts[:, 2].min())) - pad_xy
        x1 = int(np.ceil(pts[:, 2].max())) + pad_xy + 1
        slab = reader.read_slab(z0, z1, y0, y1, x0, x1) if float(pts[:, 0].max() - pts[:, 0].min()) <= 16.0 else None

        for chord in chords:
            cpts = chord.pts_zyx
            slab_c = slab
            if slab_c is None:
                slab_c = reader.read_slab(
                    int(np.floor(cpts[:, 0].min())) - pad_z,
                    int(np.ceil(cpts[:, 0].max())) + pad_z + 1,
                    int(np.floor(cpts[:, 1].min())) - pad_xy,
                    int(np.ceil(cpts[:, 1].max())) + pad_xy + 1,
                    int(np.floor(cpts[:, 2].min())) - pad_xy,
                    int(np.ceil(cpts[:, 2].max())) + pad_xy + 1,
                )

            box_lo = cpts.min(axis=0) - 4.0
            box_hi = cpts.max(axis=0) + 4.0
            r_lo = np.minimum(p_first_all, p_last_all)
            r_hi = np.maximum(p_first_all, p_last_all)
            cand_rays = np.flatnonzero(
                valid_len & np.all(r_hi >= box_lo[None, :], axis=1) & np.all(r_lo <= box_hi[None, :], axis=1)
            )

            # Pick the best matching official ray(s) that hit >= 2 GT points on this chord
            best_raw_segs: list[CertifiedSegment] = []
            best_cert_segs: list[CertifiedSegment] = []
            best_hits = 1

            # Score proximity of ray line to chord midpoint to limit work
            if len(cand_rays) > max_rays_per_chord * 4:
                mid = cpts.mean(axis=0)
                rmids = 0.5 * (p_first_all[cand_rays] + p_last_all[cand_rays])
                order = np.argsort(np.linalg.norm(rmids - mid[None, :], axis=1))
                cand_rays = cand_rays[order[: max_rays_per_chord * 4]]

            picked = 0
            for r_id in cand_rays:
                a, b = int(store.crossing_offsets[r_id]), int(store.crossing_offsets[r_id + 1])
                raw_segs = _raw_store_ray_to_segment(
                    store.origin_zyx[r_id],
                    store.step_zyx[r_id],
                    store.crossing_t[a:b],
                    store.crossing_level[a:b],
                    int(r_id),
                )
                m = match_gt_to_segments(cpts, raw_segs, max_dist_vx=3.5)
                if len(m) > best_hits:
                    best_hits = len(m)
                    best_raw_segs = raw_segs
                    c_segs, st = certify_external_ray_in_slab(
                        slab_c,
                        store.origin_zyx[r_id],
                        store.step_zyx[r_id],
                        store.crossing_t[a:b],
                        store.crossing_level[a:b],
                        ray_id=int(r_id),
                        orient_sign=float(orient_all[r_id]),
                    )
                    best_cert_segs = c_segs
                    audit_stats["rays_matched"] += 1
                    if orient_all[r_id] < 0:
                        audit_stats["inward_rays_matched"] += 1
                    for k_s in ("raw_steps", "local_valid_steps", "certified_steps", "holo_rejected"):
                        audit_stats[k_s] += st[k_s]
                    picked += 1
                    if picked >= max_rays_per_chord:
                        break

            official_raw_records.append((chord, best_raw_segs))
            official_cert_records.append((chord, best_cert_segs))

        if idx_ch % 45 == 0 or idx_ch == len(test_chains):
            print(f"  head-to-head test chains: {idx_ch}/{len(test_chains)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    raw_metrics = score_mode_on_chords(official_raw_records)
    cert_metrics = score_mode_on_chords(official_cert_records)

    # 2) Unguided slice audit at z=audit_z comparing official raw vs official+windcert
    umb_z = np.asarray(reader.z_to_umbilicus_yx(float(audit_z)), dtype=np.float64)
    z_mids = 0.5 * (p_first_all[:, 0] + p_last_all[:, 0])
    z_spans = np.abs(p_last_all[:, 0] - p_first_all[:, 0])
    near_z = np.flatnonzero(valid_len & (np.abs(z_mids - float(audit_z)) <= 3.0) & (z_spans <= 16.0))
    rng = np.random.default_rng(42)
    if len(near_z) > audit_max_rays:
        near_z = rng.choice(near_z, size=audit_max_rays, replace=False)

    # Compute full bounding box of selected rays (never truncate ray z-spans)
    sel_pts = np.concatenate([p_first_all[near_z], p_last_all[near_z]], axis=0)
    slab_audit = reader.read_slab(
        int(np.floor(sel_pts[:, 0].min())) - 4,
        int(np.ceil(sel_pts[:, 0].max())) + 5,
        int(np.floor(sel_pts[:, 1].min())) - 24,
        int(np.ceil(sel_pts[:, 1].max())) + 25,
        int(np.floor(sel_pts[:, 2].min())) - 24,
        int(np.ceil(sel_pts[:, 2].max())) + 25,
    )

    slice_raw_segs: list[CertifiedSegment] = []
    slice_cert_segs: list[CertifiedSegment] = []
    slice_audit_counts = {"rays": len(near_z), "inward_rays": int((orient_all[near_z] < 0).sum()), "raw_steps": 0, "local_valid_steps": 0, "certified_steps": 0, "holo_rejected": 0}
    for r_id in near_z:
        a, b = int(store.crossing_offsets[r_id]), int(store.crossing_offsets[r_id + 1])
        slice_raw_segs.extend(
            _raw_store_ray_to_segment(
                store.origin_zyx[r_id],
                store.step_zyx[r_id],
                store.crossing_t[a:b],
                store.crossing_level[a:b],
                int(r_id),
            )
        )
        c_segs, st = certify_external_ray_in_slab(
            slab_audit,
            store.origin_zyx[r_id],
            store.step_zyx[r_id],
            store.crossing_t[a:b],
            store.crossing_level[a:b],
            ray_id=int(r_id),
            orient_sign=float(orient_all[r_id]),
        )
        slice_cert_segs.extend(c_segs)
        for k_s in ("raw_steps", "local_valid_steps", "certified_steps", "holo_rejected"):
            slice_audit_counts[k_s] += st[k_s]

    # Export certified slice store and verify 0 inward rays
    cert_out_dir = root / "outputs" / "official_paris4_certified_z11500"
    wic_dir = export_winding_inference_crossings(
        slice_cert_segs,
        cert_out_dir / "winding_inference_crossings",
        coordinate_scale_to_base=1.0,
    )
    verify_cert = verify_winding_inference_store(wic_dir, z_to_umbilicus_yx=reader.z_to_umbilicus_yx)

    # Render comparison figure: Official raw vs Official + WindCert certified
    iz = audit_z - slab_audit.z0_working
    surf_xy = slab_audit.surface_prob[iz]
    extent = [slab_audit.x0_working, slab_audit.x1_working, slab_audit.y1_working, slab_audit.y0_working]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.0), dpi=160, constrained_layout=True)
    raw_lines = [[(float(p[2]), float(p[1])) for p in s.pts_zyx] for s in slice_raw_segs if len(s.pts_zyx) >= 2]
    cert_lines = [[(float(p[2]), float(p[1])) for p in s.pts_zyx] for s in slice_cert_segs if len(s.pts_zyx) >= 2]
    for ax, title, lines, col, lbl in (
        (axes[0], f"Official winding_surface_model (Raw, {len(raw_lines)} segs)", raw_lines, "#ff6b6b", "Official raw rays"),
        (axes[1], f"Official + windcert certify-store ({len(cert_lines)} segs, 0 inward)", cert_lines, "#06d6a0", "Holonomy-certified rays"),
    ):
        ax.imshow(surf_xy[::2, ::2], cmap="gray_r", vmin=0.0, vmax=1.0, extent=extent, interpolation="nearest")
        ax.plot(umb_z[1], umb_z[0], "*", color="#ffd166", markersize=10, label="Umbilicus")
        if lines:
            ax.add_collection(LineCollection(lines, colors=col, linewidths=1.2, alpha=0.8, label=lbl))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("x (working vx, 9.6 um)")
        ax.set_ylabel("y (working vx, 9.6 um)")
        ax.legend(loc="upper right", fontsize=8)
    fig_path = root / "docs" / "figures" / "paris4_vs_official_winding_model.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    # Load windcert generate test metrics for unified comparison (optional on fresh clone)
    wc_test_path = root / "outputs" / "phercparis4_ablation_test.json"
    if wc_test_path.is_file():
        wc_test = json.loads(wc_test_path.read_text())
        wc_m3 = wc_test["modes"]["M3"]
        wc_m0 = wc_test["modes"]["M0"]
    else:
        print(
            f"Note: {wc_test_path} not found; run `python -m windcert.eval --scroll PHercParis4 --split test` to include M0/M3 comparison.",
            flush=True,
        )
        wc_m3 = None
        wc_m0 = None
    out = {
        "official_store_total_rays": int(len(store.origin_zyx)),
        "official_store_total_crossings": int(len(store.crossing_t)),
        "official_store_inward_rays": int((orient_all < 0).sum()),
        "held_out_test_comparison": {
            "official_raw": raw_metrics,
            "official_plus_windcert": cert_metrics,
            "windcert_zero_gpu_M3": wc_m3,
            "windcert_zero_gpu_M0": wc_m0,
            "audit_stats_matched_rays": audit_stats,
        },
        "unguided_slice_audit_z11500": {
            **slice_audit_counts,
            "certified_export_verify": verify_cert,
        },
        "peak_rss_mb": peak_rss_mb(),
    }
    out_path = root / "outputs" / "paris4_vs_official_winding_model.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Certify a winding_inference_crossings store or benchmark vs official.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("benchmark-official", help="Benchmark against official S3 PHercParis4 winding_inference")
    p_bench.add_argument("--audit-z", type=int, default=11500)
    p_bench.add_argument("--audit-max-rays", type=int, default=400)

    p_cert = sub.add_parser("certify", help="Certify a local winding_inference_crossings directory")
    p_cert.add_argument("--scroll", required=True)
    p_cert.add_argument("--store", required=True)
    p_cert.add_argument("--z-min", type=int, required=True)
    p_cert.add_argument("--z-max", type=int, required=True)
    p_cert.add_argument("--z-chunk", type=int, default=32, help="Max Z thickness per slab read (prevents OOM on wide Z ranges)")
    p_cert.add_argument("--z-stride", type=int, default=0, help="If >0, sample periodic Z-bands spaced by z_stride across [z_min, z_max]")
    p_cert.add_argument("--max-z-span", type=float, default=48.0, help="Skip rays spanning more than this many Z slices (<=0 disables)")
    p_cert.add_argument("--max-rays-per-chunk", type=int, default=0, help="Deterministically cap rays certified per Z chunk (0 = no cap)")
    p_cert.add_argument("--cache-root", default="data/cache")
    p_cert.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.cmd == "benchmark-official":
        res = benchmark_vs_official_paris4(audit_z=args.audit_z, audit_max_rays=args.audit_max_rays)
        print(json.dumps(res, indent=2))
    elif args.cmd == "certify":
        t0 = time.perf_counter()
        # Fail closed on non-finite coords, zero-length steps, bad shapes, or corrupt hashes/offsets.
        # z_to_umbilicus_yx is intentionally omitted here so raw stores with inward rays can be audited/flipped.
        verify_winding_inference_store(args.store)
        z_chunk = max(1, int(args.z_chunk))
        if int(args.z_stride) < 0:
            raise ValueError(f"z_stride must be >= 0, got {args.z_stride}")
        if 0 < int(args.z_stride) < z_chunk:
            raise ValueError(
                "z_stride must be 0 or >= z_chunk to avoid overlapping bands and duplicate rays"
            )
        store = load_winding_inference_store(args.store)
        reader = ScrollReader(args.scroll, cache_root=args.cache_root)
        orient = ray_orientation(
            store.origin_zyx, store.step_zyx, store.crossing_t, store.crossing_offsets, reader.z_to_umbilicus_yx
        )
        valid_len = (store.crossing_offsets[1:] - store.crossing_offsets[:-1]) >= 2
        if not bool(valid_len.any()) or len(store.crossing_t) == 0:
            raise RuntimeError("No rays with >= 2 crossings in input store")
        first_idx = store.crossing_offsets[:-1]
        last_idx = np.maximum(first_idx, store.crossing_offsets[1:] - 1)
        safe_first = np.where(valid_len, first_idx, 0)
        safe_last = np.where(valid_len, last_idx, 0)
        z0s = store.origin_zyx[:, 0] + store.crossing_t[safe_first] * store.step_zyx[:, 0]
        z1s = store.origin_zyx[:, 0] + store.crossing_t[safe_last] * store.step_zyx[:, 0]
        z_mids = 0.5 * (z0s + z1s)
        z_spans = np.abs(z1s - z0s)
        elig_mask = valid_len & (z_mids >= args.z_min) & (z_mids <= args.z_max)
        if args.max_z_span > 0:
            elig_mask &= z_spans <= float(args.max_z_span)
        sel_all = np.flatnonzero(elig_mask)
        if len(sel_all) == 0:
            raise RuntimeError("No rays match requested z-range and z-span filter")

        segs: list[CertifiedSegment] = []
        if int(args.z_stride) > 0:
            half_w = 0.5 * z_chunk
            band_windows = [
                (max(float(args.z_min), zc - half_w), min(float(args.z_max) + 1.0, zc + half_w))
                for zc in range(int(args.z_min), int(args.z_max) + 1, int(args.z_stride))
            ]
        else:
            band_windows = [
                (float(zc0), float(min(zc0 + z_chunk, int(args.z_max) + 1)))
                for zc0 in range(int(args.z_min), int(args.z_max) + 1, z_chunk)
            ]
        print(
            f"Certifying from {len(sel_all)} eligible rays across z=[{args.z_min}, {args.z_max}] in {len(band_windows)} band(s)...",
            flush=True,
        )
        for ci, (zc0, zc1) in enumerate(band_windows):
            chunk_rays = sel_all[(z_mids[sel_all] >= zc0) & (z_mids[sel_all] < zc1)]
            if len(chunk_rays) == 0:
                continue
            if args.max_rays_per_chunk > 0 and len(chunk_rays) > args.max_rays_per_chunk:
                picks = np.linspace(0, len(chunk_rays) - 1, int(args.max_rays_per_chunk), dtype=int)
                chunk_rays = chunk_rays[picks]

            pts_all = np.concatenate(
                [
                    store.origin_zyx[chunk_rays] + store.crossing_t[first_idx[chunk_rays], None] * store.step_zyx[chunk_rays],
                    store.origin_zyx[chunk_rays] + store.crossing_t[last_idx[chunk_rays], None] * store.step_zyx[chunk_rays],
                ],
                axis=0,
            )
            z_lo = int(np.floor(pts_all[:, 0].min())) - 6
            z_hi = int(np.ceil(pts_all[:, 0].max())) + 7
            slab = reader.read_slab(
                z_lo,
                z_hi,
                int(np.floor(pts_all[:, 1].min())) - 24,
                int(np.ceil(pts_all[:, 1].max())) + 25,
                int(np.floor(pts_all[:, 2].min())) - 24,
                int(np.ceil(pts_all[:, 2].max())) + 25,
            )
            for r_id in chunk_rays:
                a, b = int(store.crossing_offsets[r_id]), int(store.crossing_offsets[r_id + 1])
                c_segs, _ = certify_external_ray_in_slab(
                    slab,
                    store.origin_zyx[r_id],
                    store.step_zyx[r_id],
                    store.crossing_t[a:b],
                    store.crossing_level[a:b],
                    ray_id=int(r_id),
                    orient_sign=float(orient[r_id]),
                )
                for s in c_segs:
                    if _is_segment_outward(s, slab):
                        segs.append(s)
            del slab
            gc.collect()
            print(
                f"  band {ci + 1}/{len(band_windows)} z=[{zc0:.0f},{zc1:.0f}): rays={len(chunk_rays)} total_segs={len(segs)}",
                flush=True,
            )

        out_root = Path(args.out)
        wic_dir = export_winding_inference_crossings(segs, out_root / "winding_inference_crossings", coordinate_scale_to_base=1.0)
        export_relative_windings_json(segs, out_root / "relative_windings.json", coordinate_scale=1.0)
        ver = verify_winding_inference_store(wic_dir, z_to_umbilicus_yx=reader.z_to_umbilicus_yx)
        if ver["num_inward_rays"] != 0:
            raise RuntimeError(
                f"Certified export unexpectedly contains {ver['num_inward_rays']} inward rays"
            )
        print(json.dumps({"wall_seconds": round(time.perf_counter() - t0, 2), **ver}, indent=2))


if __name__ == "__main__":
    main()
