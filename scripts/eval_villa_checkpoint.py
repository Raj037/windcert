#!/usr/bin/env python3
"""Evaluate fitted ScrollPrize/villa checkpoints against held-out PHercParis4 GT chains.

Subcommands
-----------
eval
    Load a ``fit_spiral.py`` checkpoint, evaluate all human-annotated winding pairs
    within ``[z_begin, z_end)`` using Villa's exact ``get_slice_to_spiral_transform`` +
    ``unwrap_shifted_radii`` forward formula, and write per-arm metrics JSON.
compare
    Merge multiple ``eval`` JSON reports, print a Markdown comparison table, write
    a combined JSON summary, and render a 2-panel comparison figure.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class HeldoutPairSet:
    """Held-out relative-winding GT pairs inside ``[z_begin, z_end)`` in ZYX order."""

    pairs_zyx: np.ndarray     # (N, 2, 3) float32
    dw_gt: np.ndarray         # (N,) float32
    chain_ids: list[str]
    num_chains: int


def extract_heldout_gt_pairs(
    gt_path: str | Path,
    *,
    z_begin: float,
    z_end: float,
    max_dw: int = 10,
) -> HeldoutPairSet:
    """Extract all ordered positive-dw GT pairs whose Z coordinates fall in ``[z_begin, z_end)``.

    ``relative_windings.json`` stores points as ``p = [x, y, z]``; this helper converts
    them into ``[z, y, x]`` for ``ScrollPrize/villa`` transforms.
    """
    data = json.loads(Path(gt_path).read_text())
    pair_list: list[np.ndarray] = []
    dw_list: list[float] = []
    chain_ids: list[str] = []
    used_chains: set[str] = set()

    for cid, col in data.get("collections", {}).items():
        pts_dict = col.get("points", {})
        if len(pts_dict) < 2:
            continue
        keys = sorted(pts_dict.keys(), key=lambda k: int(k) if str(k).isdigit() else str(k))
        pts_xyz = np.array([pts_dict[k]["p"] for k in keys], dtype=np.float64).reshape(-1, 3)
        winds = np.array([pts_dict[k]["wind_a"] for k in keys], dtype=np.float64)
        pts_zyx = pts_xyz[:, ::-1].copy()

        in_range = (pts_zyx[:, 0] >= float(z_begin)) & (pts_zyx[:, 0] < float(z_end))
        n = len(pts_zyx)
        for i in range(n):
            if not in_range[i]:
                continue
            for j in range(i + 1, n):
                if not in_range[j]:
                    continue
                dw = float(winds[j] - winds[i])
                if dw <= 0.0:
                    continue
                if dw > float(max_dw):
                    continue
                pair_list.append(np.stack([pts_zyx[i], pts_zyx[j]], axis=0))
                dw_list.append(dw)
                chain_ids.append(str(cid))
                used_chains.add(str(cid))

    if not pair_list:
        return HeldoutPairSet(
            pairs_zyx=np.zeros((0, 2, 3), dtype=np.float32),
            dw_gt=np.zeros((0,), dtype=np.float32),
            chain_ids=[],
            num_chains=0,
        )

    return HeldoutPairSet(
        pairs_zyx=np.stack(pair_list, axis=0).astype(np.float32),
        dw_gt=np.asarray(dw_list, dtype=np.float32),
        chain_ids=chain_ids,
        num_chains=len(used_chains),
    )


def summarize_pair_errors(
    predicted_dw: np.ndarray,
    gt_dw: np.ndarray,
    valid_mask: np.ndarray,
    subset_mask: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute error and tolerance metrics for a subset of evaluated GT pairs."""
    predicted_dw = np.asarray(predicted_dw, dtype=np.float64)
    gt_dw = np.asarray(gt_dw, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if subset_mask is None:
        subset_mask = np.ones_like(valid_mask, dtype=bool)
    else:
        subset_mask = np.asarray(subset_mask, dtype=bool)

    total = int(np.sum(subset_mask))
    keep = subset_mask & valid_mask & np.isfinite(predicted_dw)
    valid_count = int(np.sum(keep))
    if valid_count == 0:
        return {
            "count": total,
            "valid_count": 0,
            "valid_fraction": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "within_025": 0.0,
            "within_050": 0.0,
        }

    abs_err = np.abs(predicted_dw[keep] - gt_dw[keep])
    return {
        "count": total,
        "valid_count": valid_count,
        "valid_fraction": round(float(valid_count / max(total, 1)), 4),
        "mae": round(float(np.mean(abs_err)), 4),
        "rmse": round(float(np.sqrt(np.mean(abs_err**2))), 4),
        "p50": round(float(np.percentile(abs_err, 50)), 4),
        "p95": round(float(np.percentile(abs_err, 95)), 4),
        "within_025": round(float(np.mean(abs_err <= 0.25)), 4),
        "within_050": round(float(np.mean(abs_err <= 0.50)), 4),
    }


def _load_metrics_history(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def evaluate_checkpoint_cmd(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate a Villa ``fit_spiral.py`` checkpoint against held-out GT pairs."""
    if args.villa_dir:
        villa_path = str(Path(args.villa_dir).resolve())
        if villa_path not in sys.path:
            sys.path.insert(0, villa_path)

    import torch
    from checkpoint_io import load_checkpoint_cpu
    from flatten_spiral_checkpoint import _build_model, _checkpoint_config
    from sample_spiral import get_theta_and_radii, unwrap_shifted_radii

    pair_set = extract_heldout_gt_pairs(
        args.gt_relative_windings,
        z_begin=args.z_begin,
        z_end=args.z_end,
        max_dw=args.max_dw,
    )
    if len(pair_set.dw_gt) == 0:
        raise ValueError(
            f"No GT pairs found in z=[{args.z_begin}, {args.z_end}) in {args.gt_relative_windings}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt_path = Path(args.checkpoint).resolve()
    checkpoint = load_checkpoint_cpu(str(ckpt_path))
    config = _checkpoint_config(checkpoint)
    model = _build_model(checkpoint, config, Path(args.umbilicus).resolve(), device)

    with torch.inference_mode():
        transform = model.get_slice_to_spiral_transform()
        dr_per_winding = model.get_dr_per_winding()
        sample_pairs = torch.from_numpy(pair_set.pairs_zyx).to(device)
        spiral_pairs = transform(sample_pairs)
        theta, _radius, shifted = get_theta_and_radii(
            spiral_pairs[..., 1:], dr_per_winding
        )
        unwrapped, _adjustments = unwrap_shifted_radii(
            theta, shifted, dr_per_winding, dim=-1
        )
        predicted = ((unwrapped[:, 1] - unwrapped[:, 0]) / dr_per_winding).detach().cpu().numpy()
        valid_mask = (
            torch.isfinite(spiral_pairs).all(dim=-1).all(dim=-1)
            & torch.isfinite(unwrapped).all(dim=-1)
        ).detach().cpu().numpy()
        dr_val = float(dr_per_winding.detach().cpu().item())

    dw_gt = pair_set.dw_gt
    dw1_mask = np.isclose(dw_gt, 1.0, atol=1e-3)
    dw2_10_mask = (dw_gt >= 1.5) & (dw_gt <= 10.5)

    history = _load_metrics_history(Path(args.metrics_jsonl) if args.metrics_jsonl else None)
    report: dict[str, Any] = {
        "arm_name": args.arm_name,
        "checkpoint": str(ckpt_path),
        "completed_iterations": int(checkpoint.get("completed_iterations", 0)),
        "checkpoint_z_range": [int(checkpoint["z_begin"]), int(checkpoint["z_end"])],
        "eval_z_range": [float(args.z_begin), float(args.z_end)],
        "dr_per_winding_fitted": round(dr_val, 4),
        "gt_chains": pair_set.num_chains,
        "dw1": summarize_pair_errors(predicted, dw_gt, valid_mask, dw1_mask),
        "dw2_10": summarize_pair_errors(predicted, dw_gt, valid_mask, dw2_10_mask),
        "all_pairs": summarize_pair_errors(predicted, dw_gt, valid_mask),
        "metrics_history": history,
    }
    if history:
        report["final_train_metrics"] = history[-1].get("metrics", {})

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[{args.arm_name}] wrote {out_path}")
    return report


def compare_arm_reports(
    reports: Sequence[dict[str, Any]],
    *,
    out_json: str | Path,
    out_figure: str | Path,
) -> dict[str, Any]:
    """Build a multi-arm comparison JSON, print a Markdown summary table, and save a 2-panel PNG."""
    if not reports:
        raise ValueError("compare_arm_reports requires at least one report")

    rows: list[dict[str, Any]] = []
    print("| Arm | Iters | dw=1 MAE | dw=1 <=0.25w | dw2-10 MAE | dw2-10 <=0.25w | All MAE | All p95 |")
    print("|---|---|---|---|---|---|---|---|")
    for rep in reports:
        dw1 = rep["dw1"]
        dwm = rep["dw2_10"]
        all_p = rep["all_pairs"]
        row = {
            "arm_name": rep["arm_name"],
            "completed_iterations": rep.get("completed_iterations", 0),
            "dr_per_winding_fitted": rep.get("dr_per_winding_fitted"),
            "dw1": dw1,
            "dw2_10": dwm,
            "all_pairs": all_p,
            "final_train_metrics": rep.get("final_train_metrics", {}),
        }
        rows.append(row)
        print(
            f"| {rep['arm_name']} | {row['completed_iterations']} | "
            f"{dw1['mae']:.4f} | {dw1['within_025']*100:.1f}% | "
            f"{dwm['mae']:.4f} | {dwm['within_025']*100:.1f}% | "
            f"{all_p['mae']:.4f} | {all_p['p95']:.4f} |"
        )

    out_json_path = Path(out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    merged = {"arms": rows}
    out_json_path.write_text(json.dumps(merged, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    names = [r["arm_name"] for r in reports]
    x = np.arange(len(names))
    w = 0.28

    dw1_mae = [r["dw1"]["mae"] for r in reports]
    dwm_mae = [r["dw2_10"]["mae"] for r in reports]
    dwm_acc = [r["dw2_10"]["within_025"] * 100.0 for r in reports]

    ax0 = axes[0]
    ax0.bar(x - w / 2, dw1_mae, width=w, label="dw=1 MAE (wraps)", color="#2563eb")
    ax0.bar(x + w / 2, dwm_mae, width=w, label="dw in [2,10] MAE (wraps)", color="#059669")
    ax0.set_xticks(x)
    ax0.set_xticklabels(names, rotation=12, ha="right")
    ax0.set_ylabel("Held-Out Error (wraps, lower is better)")
    ax0.set_title("Held-Out PHercParis4 GT Error by Supervision Arm")
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(loc="upper right", fontsize=8)
    for i, val in enumerate(dwm_acc):
        ax0.text(
            x[i] + w / 2,
            dwm_mae[i] + 0.01,
            f"<=0.25w:\n{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#065f46",
        )

    ax1 = axes[1]
    has_curves = False
    for r in reports:
        hist = r.get("metrics_history") or []
        iters = [int(item.get("iteration", idx)) for idx, item in enumerate(hist) if "total_loss" in item.get("metrics", {})]
        losses = [float(item["metrics"]["total_loss"]) for item in hist if "total_loss" in item.get("metrics", {})]
        if iters:
            has_curves = True
            ax1.plot(iters, losses, linewidth=1.8, label=r["arm_name"])
    if has_curves:
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("total_loss")
        ax1.set_title("fit_spiral.py Training Loss Trajectory")
        ax1.grid(alpha=0.25)
        ax1.legend(fontsize=8)
    else:
        p50s = [r["all_pairs"]["p50"] for r in reports]
        p95s = [r["all_pairs"]["p95"] for r in reports]
        ax1.bar(x - w / 2, p50s, width=w, label="All pairs p50", color="#7c3aed")
        ax1.bar(x + w / 2, p95s, width=w, label="All pairs p95", color="#dc2626")
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, rotation=12, ha="right")
        ax1.set_ylabel("Error Quantiles (wraps)")
        ax1.set_title("Held-Out Error p50 vs p95")
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(fontsize=8)

    fig.tight_layout()
    fig_path = Path(out_figure)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)
    return merged


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate and compare Villa fit_spiral.py checkpoints.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate a checkpoint against held-out relative_windings.json.")
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--umbilicus", required=True)
    p_eval.add_argument("--gt-relative-windings", required=True)
    p_eval.add_argument("--z-begin", type=float, required=True)
    p_eval.add_argument("--z-end", type=float, required=True)
    p_eval.add_argument("--arm-name", required=True)
    p_eval.add_argument("--metrics-jsonl", default=None)
    p_eval.add_argument("--villa-dir", default=None, help="Path to ScrollPrize/villa/spiral-fitting")
    p_eval.add_argument("--max-dw", type=int, default=10)
    p_eval.add_argument("--cpu", action="store_true")
    p_eval.add_argument("--out-json", required=True)

    p_cmp = sub.add_parser("compare", help="Compare multiple eval JSON reports.")
    p_cmp.add_argument("--inputs", nargs="+", required=True)
    p_cmp.add_argument("--out-json", required=True)
    p_cmp.add_argument("--out-figure", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "eval":
        evaluate_checkpoint_cmd(args)
        return 0
    if args.cmd == "compare":
        reports = [json.loads(Path(p).read_text()) for p in args.inputs]
        compare_arm_reports(reports, out_json=args.out_json, out_figure=args.out_figure)
        return 0
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
