"""Empirical calibration on PHercParis4 relative_windings.json (dev split only).

Inspects GT chain geometry, defines the deterministic z-based dev/test split,
and streams thin real OME-Zarr slabs from anonymous S3 to verify:
1. Coordinate alignment between GT points and surface_m7-L2 peaks,
2. Empirical grad_mag line integrals DeltaPhi for Delta w = 1 vs Delta w = 2,
3. Empirical _cos values at sheets vs mid-gaps,
4. Normal alignment between lasagna normals and GT inter-wrap steps.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from windcert.io import ScrollReader


def summarize_gt_chains(gt_path: Path) -> list[dict]:
    data = json.loads(gt_path.read_text())
    cols = data["collections"]
    chains = []
    for cid, col in cols.items():
        pts_dict = col["points"]
        if not pts_dict:
            continue
        # Sort by integer point key if numeric, else insertion order
        keys = sorted(pts_dict.keys(), key=lambda k: int(k) if str(k).isdigit() else str(k))
        pts_xyz = np.array([pts_dict[k]["p"] for k in keys], dtype=np.float64).reshape(-1, 3)
        winds = np.array([pts_dict[k]["wind_a"] for k in keys], dtype=np.float64)
        z_span = float(pts_xyz[:, 2].max() - pts_xyz[:, 2].min()) if len(pts_xyz) else 0.0
        dw = np.diff(winds) if len(winds) > 1 else np.array([])
        chains.append(
            {
                "id": cid,
                "name": col.get("name", cid),
                "pts_xyz": pts_xyz,
                "winds": winds,
                "z_mean": float(pts_xyz[:, 2].mean()),
                "z_span": z_span,
                "dw": dw,
            }
        )
    return chains


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    gt_path = root / "data" / "gt" / "PHercParis4" / "relative_windings.json"
    umb_path = root / "data" / "gt" / "PHercParis4" / "umbilicus.json"

    chains = summarize_gt_chains(gt_path)
    z_means = np.array([c["z_mean"] for c in chains])
    z_spans = np.array([c["z_span"] for c in chains])
    lengths = np.array([len(c["pts_xyz"]) for c in chains])
    all_dw = np.concatenate([c["dw"] for c in chains if len(c["dw"])])

    print("=== GT CHAIN INVENTORY (PHercParis4 relative_windings.json) ===")
    print(f"Total chains: {len(chains)}, Total points: {int(lengths.sum())}")
    print(f"Chain lengths: min={lengths.min()}, median={np.median(lengths):.1f}, max={lengths.max()}")
    print(f"Chain z_mean range: [{z_means.min():.1f}, {z_means.max():.1f}]")
    print(f"Chain z_span (max-min z within chain): median={np.median(z_spans):.3f}, max={z_spans.max():.3f}")
    unique_dw, counts_dw = np.unique(all_dw, return_counts=True)
    print("Consecutive wind_a diffs:", dict(zip(unique_dw.tolist(), counts_dw.tolist())))

    # Deterministic z-split: lower 30% of z_mean (<= quantile 0.30) = DEV, upper 70% = TEST
    z_split = float(np.quantile(z_means, 0.30))
    dev_chains = [c for c in chains if c["z_mean"] <= z_split]
    test_chains = [c for c in chains if c["z_mean"] > z_split]
    print(f"\n=== DETERMINISTIC SPLIT (z_split = {z_split:.1f}) ===")
    print(f"DEV  chains: {len(dev_chains)} (pts={sum(len(c['pts_xyz']) for c in dev_chains)}), z in [{min(c['z_mean'] for c in dev_chains):.1f}, {max(c['z_mean'] for c in dev_chains):.1f}]")
    print(f"TEST chains: {len(test_chains)} (pts={sum(len(c['pts_xyz']) for c in test_chains)}), z in [{min(c['z_mean'] for c in test_chains):.1f}, {max(c['z_mean'] for c in test_chains):.1f}]")

    # Save split metadata so eval.py uses the exact same frozen split
    split_file = root / "data" / "gt" / "PHercParis4" / "split.json"
    split_file.write_text(
        json.dumps(
            {
                "z_split": z_split,
                "dev_ids": [c["id"] for c in dev_chains],
                "test_ids": [c["id"] for c in test_chains],
            },
            indent=2,
        )
    )

    # Pick up to 5 DEV chains spaced across the dev z-range for real S3 calibration
    dev_sorted = sorted(dev_chains, key=lambda c: c["z_mean"])
    pick_idx = np.linspace(0, len(dev_sorted) - 1, min(5, len(dev_sorted)), dtype=int)
    sample_chains = [dev_sorted[i] for i in pick_idx]

    reader = ScrollReader(
        "PHercParis4",
        cache_root=root / "data" / "cache",
        local_umbilicus_path=umb_path,
        local_umbilicus_is_working_scale=True,
    )
    print(
        f"\nReader initialized: working_shape={reader.working_shape_zyx}, "
        f"base_per_working={reader.base_per_working}, "
        f"grad_mag_factor={reader.grad_mag_factor}, encode_scale={reader.grad_mag_encode_scale}"
    )

    surf_at_gt = []
    surf_local_max = []
    surf_nonzero_vals = []
    cos_at_gt = []
    cos_at_mid = []
    cos_min_seg = []
    cos_max_seg = []
    dphi_dw1_raw = []
    dphi_dw1_proj = []
    normal_dots = []

    for ch in sample_chains:
        pts_xyz = ch["pts_xyz"]
        winds = ch["winds"]
        x0 = int(np.floor(pts_xyz[:, 0].min())) - 24
        x1 = int(np.ceil(pts_xyz[:, 0].max())) + 25
        y0 = int(np.floor(pts_xyz[:, 1].min())) - 24
        y1 = int(np.ceil(pts_xyz[:, 1].max())) + 25
        z0 = int(np.floor(pts_xyz[:, 2].min())) - 4
        z1 = int(np.ceil(pts_xyz[:, 2].max())) + 5
        slab = reader.read_slab(z0, z1, y0, y1, x0, x1)
        nz_vals = slab.surface_prob[slab.surface_prob > 0]
        if len(nz_vals):
            surf_nonzero_vals.append(nz_vals[:5000])

        # Sample surface & cos at each GT point
        gt_zyx = pts_xyz[:, ::-1]
        surf_vals = slab.sample_surface(gt_zyx)
        cos_vals = slab.sample_cos(gt_zyx)
        surf_at_gt.extend(surf_vals.tolist())
        cos_at_gt.extend(cos_vals.tolist())
        for x, y, z in pts_xyz:
            iz = int(np.clip(round(z) - slab.z0_working, 0, slab.surface_prob.shape[0] - 1))
            iy = int(np.clip(round(y) - slab.y0_working, 0, slab.surface_prob.shape[1] - 1))
            ix = int(np.clip(round(x) - slab.x0_working, 0, slab.surface_prob.shape[2] - 1))
            py0, py1 = max(0, iy - 2), min(slab.surface_prob.shape[1], iy + 3)
            px0, px1 = max(0, ix - 2), min(slab.surface_prob.shape[2], ix + 3)
            patch = slab.surface_prob[iz, py0:py1, px0:px1]
            surf_local_max.append(float(patch.max()))

        # Integrate grad_mag & check normal alignment along consecutive GT segments
        for k in range(len(pts_xyz) - 1):
            p0_zyx = pts_xyz[k, ::-1]
            p1_zyx = pts_xyz[k + 1, ::-1]
            disp = p1_zyx - p0_zyx
            seg_len = float(np.linalg.norm(disp))
            if seg_len < 1e-3:
                continue
            u_dir = disp / seg_len
            n_steps = max(32, int(np.ceil(seg_len * 4)))
            ts = (np.arange(n_steps, dtype=np.float64) + 0.5) / n_steps
            coords = p0_zyx[None, :] + ts[:, None] * disp[None, :]

            dens, valid = slab.sample_grad_mag(coords)
            n_vecs, n_val = slab.sample_normal(coords)
            dots = np.where(n_val, np.abs(n_vecs @ u_dir), 1.0)
            dw = abs(float(winds[k + 1] - winds[k]))
            if abs(dw - 1.0) < 1e-3 and valid.all():
                dphi_dw1_raw.append(float(np.mean(dens) * seg_len))
                dphi_dw1_proj.append(float(np.mean(dens * dots) * seg_len))

            cos_seg = slab.sample_cos(coords)
            cos_at_mid.append(float(cos_seg[len(cos_seg) // 2]))
            cos_min_seg.append(float(cos_seg.min()))
            cos_max_seg.append(float(cos_seg.max()))

            mid_idx = len(coords) // 2
            if n_val[mid_idx]:
                normal_dots.append(float(abs(np.dot(n_vecs[mid_idx], u_dir))))

        print(f"  Calibrated dev chain {ch['id']} ({ch['name']}): n={len(pts_xyz)}, z={ch['z_mean']:.1f}, slab={slab.surface_prob.shape}")

    def stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        if len(a) == 0:
            return "EMPTY"
        return (
            f"n={len(a)} | mean={a.mean():.3f} | p10={np.percentile(a,10):.3f} | "
            f"p50={np.median(a):.3f} | p90={np.percentile(a,90):.3f}"
        )

    print("\n=== EMPIRICAL CALIBRATION SUMMARY (DEV SLICES) ===")
    if surf_nonzero_vals:
        nz_cat = np.concatenate(surf_nonzero_vals)
        print("surface_m7 (>0) dist  :", stats(nz_cat), "unique_sample:", np.unique(nz_cat)[:10].round(3))
    print("surface_m7 @ GT exact :", stats(surf_at_gt))
    print("surface_m7 @ 5x5 max  :", stats(surf_local_max))
    print("DeltaPhi raw (dw == 1):", stats(dphi_dw1_raw))
    print("DeltaPhi proj(dw == 1):", stats(dphi_dw1_proj))
    print("cos @ GT sheet point  :", stats(cos_at_gt))
    print("cos @ mid-gap         :", stats(cos_at_mid))
    print("cos min along seg     :", stats(cos_min_seg))
    print("cos max along seg     :", stats(cos_max_seg))
    print("|normal . ray_dir|    :", stats(normal_dots))


if __name__ == "__main__":
    main()