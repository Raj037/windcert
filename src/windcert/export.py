"""Exporters and verifiers for ScrollPrize winding_inference_crossings v1 and VC3D relative_windings.json."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

from .holonomy import CertifiedSegment


ARTIFACT_TYPE = "winding_inference_crossings"
FORMAT_VERSION = 1
INWARD_RAY_TREND = -0.5


def _canonical_digest(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_npy_with_meta(root: Path, rel_name: str, array: np.ndarray) -> dict:
    path = root / rel_name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array, allow_pickle=False)
    return {
        "file": rel_name,
        "shape": list(array.shape),
        "dtype": str(np.dtype(array.dtype).str),
        "sha256": _sha256_file(path),
    }


def _safe_join(root: Path, *parts: str) -> Path:
    root_res = root.resolve()
    cand = root_res.joinpath(*parts).resolve()
    if not cand.is_relative_to(root_res):
        raise ValueError(f"Path traversal rejected: {parts!r} escapes {root_res}")
    return cand


def _load_and_verify_array(root: Path, description: dict, *, verify: bool = True) -> np.ndarray:
    path = _safe_join(root, str(description["file"]))
    if verify and _sha256_file(path) != description["sha256"]:
        raise ValueError(f"winding-inference array checksum mismatch: {path}")
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(value.shape) != list(description["shape"]):
        raise ValueError(f"winding-inference array shape mismatch: {path}")
    if np.dtype(value.dtype).str != str(description["dtype"]):
        raise ValueError(f"winding-inference array dtype mismatch: {path}")
    return value


def ray_orientation(
    origin: np.ndarray,
    step: np.ndarray,
    crossing_t: np.ndarray,
    offset: np.ndarray,
    z_to_umbilicus_yx: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Exact mirror of ``ScrollPrize/villa/spiral-fitting/winding_supervision.py:ray_orientation``."""
    origin = np.asarray(origin, dtype=np.float64)
    step = np.asarray(step, dtype=np.float64)
    crossing_t = np.asarray(crossing_t, dtype=np.float64)
    offset = np.asarray(offset, dtype=np.int64)
    sign = np.ones(len(origin), dtype=np.float32)
    first = offset[:-1]
    last = offset[1:] - 1
    rays = np.flatnonzero(last > first)
    if not len(rays):
        return sign

    def radius(t: np.ndarray) -> np.ndarray:
        points = origin[rays] + t[:, None] * step[rays]
        centre = np.asarray(z_to_umbilicus_yx(points[:, 0]), dtype=np.float64)
        return np.linalg.norm(points[:, 1:] - centre, axis=-1)

    t_first = crossing_t[first[rays]]
    t_last = crossing_t[last[rays]]
    if np.any(t_last < t_first):
        raise ValueError("crossing_t must be non-decreasing per ray in ray_orientation")
    for r_idx in rays:
        a, b = int(offset[r_idx]), int(offset[r_idx + 1])
        if b - a >= 2 and np.any(np.diff(crossing_t[a:b]) < 0):
            raise ValueError("crossing_t must be non-decreasing per ray in ray_orientation")
    span = (t_last - t_first) * np.linalg.norm(step[rays], axis=-1)
    r_first = radius(t_first)
    r_last = radius(t_last)
    if not (np.isfinite(r_first).all() and np.isfinite(r_last).all() and np.isfinite(span).all()):
        sign[rays[~(np.isfinite(r_first) & np.isfinite(r_last) & np.isfinite(span))]] = np.nan
    trend = (r_last - r_first) / np.maximum(span, 1e-9)
    valid_trend = np.isfinite(trend) & (span > 1e-9)
    sign[rays[valid_trend & (trend < INWARD_RAY_TREND)]] = -1.0
    sign[rays[~valid_trend]] = np.nan
    return sign


def export_winding_inference_crossings(
    segments: list[CertifiedSegment],
    output_dir: Path | str,
    *,
    coordinate_scale_to_base: float = 1.0,
    shard_name: str = "shard_0000",
    extra_metadata: dict | None = None,
) -> Path:
    """Write a ``winding_inference_crossings`` v1 store compatible with ``WindingInferenceStore``.

    Each ``CertifiedSegment`` becomes an independent ray whose ``crossing_level``
    starts at ``0`` and increments by ``+1`` along the outward ray direction.
    """
    out_root = Path(output_dir)
    shard_root = out_root / shard_name
    shard_root.mkdir(parents=True, exist_ok=True)

    valid_segs = [s for s in segments if len(s.t_crossings) >= 2]
    n_rays = len(valid_segs)

    origins = np.zeros((n_rays, 3), dtype=np.float32)
    steps = np.zeros((n_rays, 3), dtype=np.float32)
    seed_winding = np.zeros((n_rays,), dtype=np.int16)
    offsets = np.zeros((n_rays + 1,), dtype=np.int64)

    t_chunks: list[np.ndarray] = []
    lvl_chunks: list[np.ndarray] = []
    cursor = 0
    scale = float(coordinate_scale_to_base)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"coordinate_scale_to_base must be finite and > 0, got {coordinate_scale_to_base!r}")

    for idx, seg in enumerate(valid_segs):
        orig_v = np.asarray(seg.origin_zyx, dtype=np.float64)
        step_v = np.asarray(seg.unit_dir_zyx, dtype=np.float64)
        t_v = np.asarray(seg.t_crossings, dtype=np.float64)
        if orig_v.shape != (3,) or step_v.shape != (3,):
            raise ValueError("Segment origin_zyx and unit_dir_zyx must have shape (3,)")
        if not (np.isfinite(orig_v).all() and np.isfinite(step_v).all() and np.isfinite(t_v).all()):
            raise ValueError("Segment contains non-finite coordinates or crossing_t values")
        if float(np.linalg.norm(step_v)) <= 1e-8:
            raise ValueError("Segment unit_dir_zyx has zero/degenerate length")
        if np.any(np.diff(t_v) < 0):
            raise ValueError("Segment t_crossings must be non-decreasing")
        if len(t_v) > np.iinfo(np.int16).max:
            raise ValueError(f"Segment has {len(t_v)} crossings, exceeding int16 crossing_level limit")
        origins[idx] = (orig_v * scale).astype(np.float32)
        steps[idx] = (step_v * scale).astype(np.float32)
        t_vals = t_v.astype(np.float32)
        lvls = np.arange(len(t_vals), dtype=np.int16)
        t_chunks.append(t_vals)
        lvl_chunks.append(lvls)
        cursor += len(t_vals)
        offsets[idx + 1] = cursor

    crossing_t = np.concatenate(t_chunks) if t_chunks else np.empty((0,), dtype=np.float32)
    crossing_level = np.concatenate(lvl_chunks) if lvl_chunks else np.empty((0,), dtype=np.int16)

    arrays_meta = {
        "ray_origin_zyx": _save_npy_with_meta(shard_root, "ray_origin_zyx.npy", origins),
        "ray_step_zyx": _save_npy_with_meta(shard_root, "ray_step_zyx.npy", steps),
        "crossing_t": _save_npy_with_meta(shard_root, "crossing_t.npy", crossing_t),
        "crossing_level": _save_npy_with_meta(shard_root, "crossing_level.npy", crossing_level),
        "seed_winding": _save_npy_with_meta(shard_root, "seed_winding.npy", seed_winding),
        "crossing_offsets": _save_npy_with_meta(shard_root, "crossing_offsets.npy", offsets),
    }

    manifest: dict = {
        "artifact_type": ARTIFACT_TYPE,
        "format_version": FORMAT_VERSION,
        "coordinate_order": "zyx",
        "num_rays": int(n_rays),
        "num_crossings": int(len(crossing_t)),
        "shards": [
            {
                "name": shard_name,
                "num_retained_rays": int(n_rays),
                "num_crossings": int(len(crossing_t)),
                "arrays": arrays_meta,
            }
        ],
    }
    if extra_metadata:
        manifest["metadata"] = extra_metadata

    identity_view = copy.deepcopy(manifest)
    identity_view.pop("fingerprint", None)
    manifest["fingerprint"] = _canonical_digest(identity_view)

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out_root


def verify_winding_inference_store(
    store_dir: Path | str,
    *,
    z_to_umbilicus_yx: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Validate manifest fingerprint, SHA-256 checksums, shapes/dtypes, and ray orientation."""
    root = Path(store_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"winding-inference manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("artifact_type") != ARTIFACT_TYPE:
        raise ValueError(f"not a winding-inference crossing store: {root}")
    if int(manifest.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError(f"unsupported winding-inference format version: {manifest.get('format_version')!r}")
    if manifest.get("coordinate_order") != "zyx":
        raise ValueError("winding-inference coordinates must use zyx order")

    identity_view = copy.deepcopy(manifest)
    claimed_fp = identity_view.pop("fingerprint", None)
    identity_view.pop("elapsed_seconds", None)
    identity_view.pop("export_workers", None)
    identity_view.pop("rays_per_task", None)
    for shard in identity_view.get("shards", []):
        shard.pop("elapsed_seconds", None)
    if claimed_fp != _canonical_digest(identity_view):
        raise ValueError("winding-inference manifest fingerprint mismatch")

    origins, steps, ts, lvls = [], [], [], []
    offsets = [np.array([0], dtype=np.int64)]
    base = 0
    for shard in manifest["shards"]:
        sroot = _safe_join(root, str(shard["name"]))
        arrays = shard["arrays"]
        orig = _load_and_verify_array(sroot, arrays["ray_origin_zyx"], verify=True)
        stp = _load_and_verify_array(sroot, arrays["ray_step_zyx"], verify=True)
        ct = _load_and_verify_array(sroot, arrays["crossing_t"], verify=True)
        cl = _load_and_verify_array(sroot, arrays["crossing_level"], verify=True)
        sw = _load_and_verify_array(sroot, arrays["seed_winding"], verify=True)
        if ct.ndim != 1 or cl.ndim != 1:
            raise ValueError(f"crossing_t and crossing_level must be 1D in {sroot}")
        if len(sw) != len(orig):
            raise ValueError(f"seed/ray counts disagree in {sroot}")
        loc_off = _load_and_verify_array(sroot, arrays["crossing_offsets"], verify=True)
        if orig.ndim != 2 or orig.shape[1] != 3 or stp.shape != orig.shape:
            raise ValueError(f"ray_origin_zyx/ray_step_zyx must both have shape (N, 3) in {sroot}")
        if loc_off.ndim != 1 or len(loc_off) != len(orig) + 1 or int(loc_off[0]) != 0 or np.any(np.diff(loc_off) < 0):
            raise ValueError(f"invalid per-shard crossing_offsets in {sroot}")
        if int(loc_off[-1]) != len(ct) or len(ct) != len(cl):
            raise ValueError(f"per-shard crossing counts disagree in {sroot}")
        if len(sw) > 0 and not np.isfinite(sw).all():
            raise ValueError(f"seed_winding contains non-finite values in {sroot}")
        origins.append(orig)
        steps.append(stp)
        ts.append(ct)
        lvls.append(cl)
        offsets.append(np.asarray(loc_off[1:], dtype=np.int64) + base)
        base += int(loc_off[-1])

    origin_np = np.concatenate(origins) if origins else np.empty((0, 3), dtype=np.float32)
    step_np = np.concatenate(steps) if steps else np.empty((0, 3), dtype=np.float32)
    t_np = np.concatenate(ts) if ts else np.empty((0,), dtype=np.float32)
    lvl_np = np.concatenate(lvls) if lvls else np.empty((0,), dtype=np.int16)
    offset_np = np.concatenate(offsets)

    if len(offset_np) != len(origin_np) + 1:
        raise ValueError("ray/offset counts disagree")
    if len(offset_np) == 0 or int(offset_np[0]) != 0 or np.any(np.diff(offset_np) < 0):
        raise ValueError("crossing offsets must start at 0 and be non-decreasing")
    if int(offset_np[-1]) != len(t_np) or len(t_np) != len(lvl_np):
        raise ValueError("crossing counts disagree")
    if int(manifest["num_rays"]) != len(origin_np) or int(manifest["num_crossings"]) != len(t_np):
        raise ValueError("manifest summary counts disagree")

    if len(origin_np) > 0:
        if not np.isfinite(origin_np).all():
            raise ValueError("ray_origin_zyx contains non-finite values")
        if not np.isfinite(step_np).all():
            raise ValueError("ray_step_zyx contains non-finite values")
        step_norms = np.linalg.norm(step_np.astype(np.float64), axis=1)
        if np.any(step_norms <= 1e-8):
            raise ValueError("ray_step_zyx contains zero-length or degenerate steps")
    if len(t_np) > 0 and not np.isfinite(t_np).all():
        raise ValueError("crossing_t contains non-finite values")
    if len(lvl_np) > 0 and not np.isfinite(lvl_np).all():
        raise ValueError("crossing_level contains non-finite values")
    for r_idx in range(len(origin_np)):
        a, b = int(offset_np[r_idx]), int(offset_np[r_idx + 1])
        if b - a >= 2 and np.any(np.diff(t_np[a:b]) < 0):
            raise ValueError(f"crossing_t must be non-decreasing per ray (ray {r_idx})")

    inward_count = 0
    if z_to_umbilicus_yx is not None:
        orient = ray_orientation(origin_np, step_np, t_np, offset_np, z_to_umbilicus_yx)
        if not np.isfinite(orient).all():
            raise ValueError("ray orientation contains non-finite values")
        inward_count = int((orient < 0).sum())

    return {
        "num_rays": int(len(origin_np)),
        "num_crossings": int(len(t_np)),
        "num_inward_rays": inward_count,
        "fingerprint": claimed_fp,
    }


def export_relative_windings_json(
    segments: list[CertifiedSegment],
    output_path: Path | str,
    *,
    coordinate_scale: float = 1.0,
    color: tuple[float, float, float] = (0.15, 0.78, 0.55),
) -> Path:
    """Export certified segments as VC3D / ``spiral-input`` ``relative_windings.json`` (XYZ)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    collections: dict[str, dict] = {}

    scale = float(coordinate_scale)
    col_idx = 1
    pt_idx = 100
    for seg in segments:
        if len(seg.t_crossings) < 2:
            continue
        pts_dict: dict[str, dict] = {}
        for k, pt_zyx in enumerate(seg.pts_zyx):
            pt_xyz = [float(pt_zyx[2] * scale), float(pt_zyx[1] * scale), float(pt_zyx[0] * scale)]
            pts_dict[str(pt_idx)] = {
                "p": pt_xyz,
                "wind_a": float(k),
            }
            pt_idx += 1

        collections[str(col_idx)] = {
            "autoFillConstant": 0.0,
            "autoFillMode": 1,
            "color": list(color),
            "metadata": {
                "winding_is_absolute": False,
                "generator": "windcert",
                "mean_confidence": float(np.mean(seg.confidence)) if len(seg.confidence) else 1.0,
                "min_zero_plaquettes": int(np.min(seg.step_support_zero)) if len(seg.step_support_zero) else 0,
            },
            "name": f"windcert_{col_idx}",
            "points": pts_dict,
        }
        col_idx += 1

    out.write_text(json.dumps({"collections": collections}, indent=2))
    return out
