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
        keys = sorted(pts_dict.keys(), key=lambda k: (0, int(k)) if str(k).isdigit() else (1, str(k)))
        pts_xyz = np.array([pts_dict[k]["p"] for k in keys], dtype=np.float64).reshape(-1, 3)
        winds = np.array([pts_dict[k]["wind_a"] for k in keys], dtype=np.float64)
        pts_zyx = pts_xyz[:, ::-1].copy()

        in_range = (pts_zyx[:, 0] >= float(z_begin)) & (pts_zyx[:, 0] < float(z_end))
        n = len(pts_zyx)
        for i in range(n):
            if not in_range[i] or not np.isfinite(pts_zyx[i]).all():
                continue
            for j in range(i + 1, n):
                if not in_range[j] or not np.isfinite(pts_zyx[j]).all():
                    continue
                dw = float(winds[j] - winds[i])
                if not np.isfinite(dw) or dw <= 0.0:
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
    keep = subset_mask & valid_mask & np.isfinite(predicted_dw) & np.isfinite(gt_dw)
    valid_count = int(np.sum(keep))
    if valid_count == 0:
        return {
            "count": total,
            "valid_count": 0,
            "valid_fraction": 0.0,
            "scored": False,
            "mae": None,
            "rmse": None,
            "p50": None,
            "p95": None,
            "within_025": None,
            "within_050": None,
        }

    abs_err = np.abs(predicted_dw[keep] - gt_dw[keep])
    return {
        "count": total,
        "valid_count": valid_count,
        "valid_fraction": round(float(valid_count / max(total, 1)), 4),
        "scored": True,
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
    """Build a multi-arm comparison JSON, print a Markdown summary table, and save a publication-grade 3-panel PNG."""
    if not reports:
        raise ValueError("compare_arm_reports requires at least one report")

    rows: list[dict[str, Any]] = []
    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None:
            return "N/A"
        return f"{float(v) * 100:.1f}%" if pct else f"{float(v):.4f}"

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
            f"{_fmt(dw1['mae'])} | {_fmt(dw1['within_025'], pct=True)} | "
            f"{_fmt(dwm['mae'])} | {_fmt(dwm['within_025'], pct=True)} | "
            f"{_fmt(all_p['mae'])} | {_fmt(all_p['p95'])} |"
        )

    out_json_path = Path(out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    merged = {"arms": rows}
    out_json_path.write_text(json.dumps(merged, indent=2) + "\n")

    display_map = {
        "arm_a_official_raw": "Official Raw\n(100% Z)",
        "arm_b_official_windcert": "Official + WindCert\n(11 Z-bands)",
        "arm_c_pure_windcert": "Pure WindCert\n(11 Z-slices)",
    }
    legend_map = {
        "arm_a_official_raw": "Official Raw (100% Z)",
        "arm_b_official_windcert": "Official + WindCert (11 bands)",
        "arm_c_pure_windcert": "Pure WindCert (11 slices)",
    }
    line_colors = {
        "arm_a_official_raw": "#4B5563",
        "arm_b_official_windcert": "#0072B2",
        "arm_c_pure_windcert": "#009E73",
    }
    fallback_colors = ["#4B5563", "#0072B2", "#009E73", "#D55E00", "#CC79A7"]

    labels = [display_map.get(r["arm_name"], r["arm_name"]) for r in reports]
    x = np.arange(len(labels))
    w = 0.34

    def _style_ax(ax: plt.Axes) -> None:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#374151")
        ax.spines["bottom"].set_color("#374151")
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=9, colors="#1F2937")

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.1), dpi=220, facecolor="white")

    # Panel (a): Internal Villa supervision consistency (fallback to p50/p95 if metrics missing)
    ax0 = axes[0]
    _style_ax(ax0)
    has_internal = all(
        "dense_spacing_winding_model_relative_residual_abs_mean" in (r.get("final_train_metrics") or {})
        and "dense_spacing_winding_model_density_residual_abs_mean" in (r.get("final_train_metrics") or {})
        for r in reports
    )
    if has_internal:
        rel_res = [float(r["final_train_metrics"]["dense_spacing_winding_model_relative_residual_abs_mean"]) for r in reports]
        dens_res = [float(r["final_train_metrics"]["dense_spacing_winding_model_density_residual_abs_mean"]) for r in reports]
        rel_val = [float(r["final_train_metrics"].get("dense_spacing_winding_model_relative_valid_fraction", 0.0)) * 100.0 for r in reports]
        b1 = ax0.bar(x - w / 2, rel_res, width=w, color="#0072B2", edgecolor="white", linewidth=0.6, label="Relative-pair residual", zorder=3)
        b2 = ax0.bar(x + w / 2, dens_res, width=w, color="#56B4E9", edgecolor="white", linewidth=0.6, label="Density-pair residual", zorder=3)
        ymax0 = max(max(rel_res), max(dens_res), 1e-3)
        ax0.set_ylim(0.0, ymax0 * 1.42)
        for bar, val in zip(b1, rel_res):
            ax0.text(bar.get_x() + bar.get_width() / 2, val + ymax0 * 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=8.2, color="#111827")
        for bar, val in zip(b2, dens_res):
            ax0.text(bar.get_x() + bar.get_width() / 2, val + ymax0 * 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=8.2, color="#111827")
        for i, vfrac in enumerate(rel_val):
            top_pair = max(rel_res[i], dens_res[i])
            ax0.text(x[i], top_pair + ymax0 * 0.12, f"Valid: {vfrac:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F766E")
        ax0.set_ylabel("Mean |residual| (wraps, lower is better)", fontsize=9.5, color="#111827")
        ax0.set_title("(a) Villa Internal Residual (iter 4000)", fontsize=11, fontweight="bold", pad=22, color="#111827")
    else:
        p50s = [float(r["all_pairs"]["p50"]) if r["all_pairs"]["p50"] is not None else 0.0 for r in reports]
        p95s = [float(r["all_pairs"]["p95"]) if r["all_pairs"]["p95"] is not None else 0.0 for r in reports]
        b1 = ax0.bar(x - w / 2, p50s, width=w, color="#0072B2", edgecolor="white", linewidth=0.6, label="All pairs p50", zorder=3)
        b2 = ax0.bar(x + w / 2, p95s, width=w, color="#D55E00", edgecolor="white", linewidth=0.6, label="All pairs p95", zorder=3)
        ymax0 = max(max(p50s), max(p95s), 1e-3)
        ax0.set_ylim(0.0, ymax0 * 1.32)
        for bar, val in list(zip(b1, p50s)) + list(zip(b2, p95s)):
            ax0.text(bar.get_x() + bar.get_width() / 2, val + ymax0 * 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=8.2, color="#111827")
        ax0.set_ylabel("Error Quantiles (wraps)", fontsize=9.5, color="#111827")
        ax0.set_title("(a) Held-Out Error p50 vs p95", fontsize=11, fontweight="bold", pad=22, color="#111827")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=8.5)
    ax0.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.2)

    # Panel (b): Training loss trajectory on log scale (shows converged separation cleanly)
    ax1 = axes[1]
    _style_ax(ax1)
    ax1.grid(axis="x", color="#F3F4F6", linewidth=0.6, zorder=0)
    has_curves = False
    for idx, r in enumerate(reports):
        hist = r.get("metrics_history") or []
        iters = [int(item.get("iteration", j)) for j, item in enumerate(hist) if "total_loss" in item.get("metrics", {})]
        losses = [float(item["metrics"]["total_loss"]) for item in hist if "total_loss" in item.get("metrics", {})]
        if iters and all(v > 0 for v in losses):
            has_curves = True
            col = line_colors.get(r["arm_name"], fallback_colors[idx % len(fallback_colors)])
            base_lbl = legend_map.get(r["arm_name"], r["arm_name"])
            ax1.plot(iters, losses, linewidth=2.1, color=col, label=f"{base_lbl} (final {losses[-1]:.2f})", zorder=3)
    if has_curves:
        ax1.set_yscale("log")
        ax1.set_xlabel("Iteration", fontsize=9.5, color="#111827")
        ax1.set_ylabel("Total loss (log scale)", fontsize=9.5, color="#111827")
        ax1.set_title("(b) fit_spiral.py Training Loss", fontsize=11, fontweight="bold", pad=22, color="#111827")
        ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.0)
    else:
        ax1.text(0.5, 0.5, "No training loss history", ha="center", va="center", transform=ax1.transAxes, fontsize=9, color="#6B7280")
        ax1.set_title("(b) fit_spiral.py Training Loss", fontsize=11, fontweight="bold", pad=22, color="#111827")

    # Panel (c): Held-out PHercParis4 GT error (dw=1 and dw in [2,10])
    ax2 = axes[2]
    _style_ax(ax2)
    dw1_raw = [r["dw1"]["mae"] for r in reports]
    dwm_raw = [r["dw2_10"]["mae"] for r in reports]
    dw1_mae = [float(v) if v is not None else 0.0 for v in dw1_raw]
    dwm_mae = [float(v) if v is not None else 0.0 for v in dwm_raw]
    b1 = ax2.bar(x - w / 2, dw1_mae, width=w, color="#0072B2", edgecolor="white", linewidth=0.6, label="dw = 1 MAE", zorder=3)
    b2 = ax2.bar(x + w / 2, dwm_mae, width=w, color="#009E73", edgecolor="white", linewidth=0.6, label="dw in [2, 10] MAE", zorder=3)
    ymax2 = max(max(dw1_mae), max(dwm_mae), 1e-3)
    ax2.set_ylim(0.0, ymax2 * 1.32)
    for bar, raw_v, val in list(zip(b1, dw1_raw, dw1_mae)) + list(zip(b2, dwm_raw, dwm_mae)):
        lbl_txt = f"{val:.3f}" if raw_v is not None else "N/A"
        ax2.text(bar.get_x() + bar.get_width() / 2, val + ymax2 * 0.025, lbl_txt, ha="center", va="bottom", fontsize=8.2, color="#111827")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Held-out MAE (wraps, lower is better)", fontsize=9.5, color="#111827")
    ax2.set_title("(c) Held-Out PHercParis4 GT Error", fontsize=11, fontweight="bold", pad=22, color="#111827")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.2)

    fig.suptitle(
        "Official ScrollPrize/villa fit_spiral.py A100 Benchmark (PHercParis4, z = [15000, 16000), 4000 steps)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
        color="#111827",
    )
    if all(r["arm_name"] in display_map for r in reports):
        fig.text(
            0.5,
            0.012,
            "Note: In this bounded Colab run, WindCert arms sampled 11 thin Z-bands (z_stride = 100) vs 108,348 full-Z rays in Official Raw, leaving 100-slice blind gaps over major held-out GT chains (z = 15333.6, 15376.2).",
            ha="center",
            va="bottom",
            fontsize=8.2,
            style="italic",
            color="#4B5563",
        )
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.17, top=0.80, wspace=0.25)
    else:
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.80, wspace=0.25)

    fig_path = Path(out_figure)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.18)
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
