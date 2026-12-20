# `windcert` — Holonomy-Certified Relative-Winding Constraint Generator

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`windcert` is a CPU-only, zero-GPU-training constraint generator and certifier targeting **Vesuvius Challenge Open Problem #5 (Automated Relative-Winding Annotations / Spiral Fit)**. Given any scroll with `surface_m7` sheet segmentations and `lasagna` winding-field predictions hosted on `s3://vesuvius-challenge-open-data/`, `windcert` emits **holonomy-certified relative-winding constraints** in both `winding_inference_crossings` v1 format (sharded `.npy` + `manifest.json`) and Vesuvius `relative_windings.json` format.

Instead of trusting unconstrained neural winding-field regressions—which skip sheets, hallucinate crossings inside delaminated air gaps, and flip ray orientation near degenerate scroll geometry—`windcert` couples **ray-projected winding physics** with **discrete 2D transverse holonomy loops** (`∮ Δw = 0`) and **strict inward-ray orientation gating**.

---

## Key Results at a Glance

1. **Held-out `PHercParis4` Test Benchmark (178 chains, 507 straight chords, `z ∈ [10652.4, 17252.6]`):**
   - Cuts multi-wrap (`dw ∈ [2, 10]`) skip rate by **4.9×** (`1.99%` in unconstrained `M0` → **`0.41%`** in `M3`).
   - Raises multi-wrap exact accuracy vs unconstrained `M0` while trading off coverage (on `dw=1`, `M3` exact accuracy is `99.15%` vs `M0` `98.87%`; on `dw∈[2,10]`, `M3` `97.11%` / MAE `0.029` trails `M2` slightly at `97.29%` / MAE `0.027` and ties `M1` on MAE `0.029`, while achieving the lowest skip rate `0.41%` and highest segment purity `97.6%`):
     - `dw = 1`: **`99.2%`** exact accuracy (`0.9915`, `0.0%` skip rate) at **`58.8%` coverage** (down from `74.2%` in unconstrained `M0`).
     - `dw ∈ [2, 10]`: **`97.1%`** exact accuracy (`0.9711`), **`0.41%`** skip rate, MAE **`0.029`** wraps, at **`51.5%` coverage** (down from `78.2%` in `M0`).
     - Segment purity (all steps in a segment exact): `95.3%` → **`97.6%`**.
   - Runs in **`1.564 s`** algorithm time on an Apple M1 CPU (`7.8 s` total warm-cache wall time, `256.7 MB` peak RSS).
2. **Audit of Official `PHercParis4` `winding_inference` Store (`winding_inference_crossings` v1):**
   - Auditing `s3://vesuvius-challenge-open-data/PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/winding_inference` (`1,147,551` rays / `22,706,484` crossings) identifies **`4,850` inward rays (`0.42%`)** (`ray_dir · u_dir < 0`).
   - On an 81-ray planar slice (`z = 11500 ± 3`), only **`51.3%`** (`769 / 1499`) of official raw ray steps satisfy local physical crossing checks (`M1/M2`), and only **`153`** (`10.2%` of raw, `19.9%` of local-valid) survive strict 2D `surface_m7` transverse holonomy (`616` rejected by topological loop defects).
3. **Downstream Proof on Real Raw CT Unwrapping (`PHercParis4` & Unread Grand Prize Scroll `PHerc0125`):**
   - Solving a sparse 2D Poisson winding field `w(y, x)` directly from constrained pairs cuts inter-sheet **Gap-Jump Fraction** by **2.8× on `PHercParis4`** (`23.43%` → **`8.37%`**, Pair RMSE `0.0310` → **`0.0204`**) and **3.0× on `PHerc0125`** (`43.09%` → **`14.31%`**, Pair RMSE `0.0681` → **`0.0286`**), yielding cleaner, coherent papyrus fiber textures directly on iso-winding surfaces extracted from raw 2.4 µm / 9.36 µm CT.
4. **Generalization Across 4 Scrolls with Zero Re-Training (`num_inward_rays == 0`):**
   - Runs cleanly on `PHercParis4`, `PHerc0125`, `PHerc0332` (3-slice 3D run), and `PHerc0800` in fit-level working coordinates (`coordinate_scale_to_base = 1.0`) under `1.04 GB` peak RSS.
5. **Drop-In `ScrollPrize/villa` `fit_spiral.py` A100 GPU Integration (`PHercParis4`, `z ∈ [15000, 16000)`, 4,000 steps):**
   - All 3 arms (`arm_a_official_raw`, `arm_b_official_windcert`, `arm_c_pure_windcert`) ran end-to-end inside upstream `fit_spiral.py` with `0` non-finite gradient steps, improving **internal** optimization metrics (`total_loss` `7.014` → **`5.730`**, `sym_dirichlet` distortion `4.687` → **`3.800`**, valid relative-pair fraction `20.0%` → **`58.6%`**, internal relative-pair residual `0.1900` → **`0.0134`**, **14.1× lower**).
   - **Trade-off / negative held-out result:** Under the sparse 11-Z-band (`z_stride=100`, ~56× fewer rays) Colab setup, **held-out ground-truth error worsened** on the 2,189 held-out GT pairs (`dw = 1` MAE `0.3096` → `0.3656` [Arm B] / `0.3493` [Arm C]; all-pairs MAE `0.6764` → `0.9076` [Arm B] / `0.8526` [Arm C]). See Section 5 below for the full table and sparse-Z coverage note.

---

## Why Unconstrained Winding Fields Fail (and How `windcert` Fixes It)

![Comparison against official PHercParis4 winding_inference](docs/figures/paris4_vs_official_winding_model.png)

Calibrating `lasagna` and `surface_m7` against human-annotated chains on `PHercParis4` reveals three systematic failure modes in raw `M0` / unconstrained winding predictions:

1. **Vector Projection Bias & Tangential Grazing:** `lasagna` outputs `(cos(2πw), sin(2πw), ∇φ_z, ∇φ_y, ∇φ_x)`. Near flattened scroll bends, unconstrained rays graze sheets tangentially (`|n · ray_dir| < 0.45`) or step past faint wraps without registering an integer jump.
2. **Air-Gap `cos(2πw)` Hallucination:** Inspecting raw CT (`20260411134726-2.400um-0.2m-78keV-masked.zarr/2`) at `PHercParis4` `Chain 265, t=90.8` confirms large delaminated gaps have background air CT intensities (`30–35` vs `97–145` in papyrus), yet `lasagna`'s `cos` channel smoothly hallucinates sheet-like oscillations across empty air. **`use_cos_rescue` must remain `False`**: phase valleys cannot substitute for physical `surface_m7` evidence.
3. **Topological Loop Defects & Inward Rays:** Independent 1D ray walks disagree on sheet counts along neighboring rays. A discrete 2D plaquette formed by transverse `surface_m7` components must close with zero net winding error (`w_forward - w_backward == 0`). Rays pointing toward the umbilicus (`ray_dir · u_dir < 0`) flip the sign of `Δw` unless gated by geometric orientation.

### The `windcert` Pipeline (`M0` → `M3`)

| Stage | Mechanism | What It Eliminates |
|---|---|---|
| **`M0` (Raw Baseline)** | `surface_m7 > 0` peak/run centers; every adjacent crossing gets `Δw = +1`. | Uncalibrated baseline; suffers skips, false merges, inward rays. |
| **`M1` (Ray-Projected Physics)** | Rejects steps whose projected phase advance `Δφ_proj` falls outside `[0.55, 1.45]`. | Hallucinated intra-sheet splits and missed-sheet double skips (`Δφ ≈ 2`). |
| **`M2` (+ Orientation & Normal Gate)** | Requires `cos(2πw) ≤ 0.25` inter-sheet trough and local surface alignment `|n · ray_dir| ≥ 0.45` (outward orientation is enforced by callers / `export.py`). | Grazing tangency artifacts and missing-trough false crossings. |
| **`M3` (+ 2D Transverse Holonomy)** | Traces `surface_m7` components transversely by `Δu` and requires two neighboring rays separated by coherent sheet links to close with `∮ Δw = 0` on plaquettes. | Topologically inconsistent local steps and fragmented wrap jumps across tears/delaminations. |

---

## Quantitative Benchmarks

### 1. Held-Out `PHercParis4` Ablation (`dev` vs `test`, Split Frozen at `z_split = 10648.7`)

Human-annotated chains from `dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/` were split strictly by Z coordinate: **76 `dev` chains** (291 multi-wrap chords, `z ∈ [6528.3, 10614.8]`) for calibration, and **178 `test` chains** (507 multi-wrap chords, `z ∈ [10652.4, 17252.6]`) held out for final evaluation (`max_perp_dev_vx = 3.0`).

| Split | Mode | Emitted Segs | `dw=1` Cov / Exact | `dw∈[2,10]` Cov / Exact | `dw∈[2,10]` Skip Rate | `dw∈[2,10]` MAE | Seg Purity (All Exact) |
|---|---|---|---|---|---|---|---|
| **Dev** | `M0` | 265 | 69.0% / 99.4% | 75.6% / 94.8% | 2.7% | 0.062 | 96.2% |
| **Dev** | `M1` | 252 | 62.3% / 99.6% | 59.1% / 97.9% | 0.7% | 0.021 | 98.7% |
| **Dev** | `M2` | 252 | 62.3% / 99.6% | 59.1% / 97.9% | 0.7% | 0.021 | 98.7% |
| **Dev** | **`M3`** | **246** | **60.2% / 99.8%** | **55.3% / 99.1%** | **0.0%** | **0.009** | **99.5%** |
| **Test** | `M0` | 467 | 74.2% / 98.9% | 78.2% / 94.1% | 1.99% | 0.064 | 95.3% |
| **Test** | `M1` | 442 | 64.1% / 99.0% | 59.7% / 97.2% | 0.5% | 0.029 | 96.8% |
| **Test** | `M2` | 440 | 63.5% / 99.1% | 57.6% / 97.3% | 0.5% | 0.027 | 97.3% |
| **Test** | **`M3`** | **415** | **58.8% / 99.2%** | **51.5% / 97.1%** | **0.41%** | **0.029** | **97.6%** |

Dev benchmark runtime: `4.95 s` warm-cache (`342.1 MB` RSS). Test benchmark runtime: `7.8 s` warm-cache (`1.564 s` pure `M3` algo time, `256.7 MB` RSS). Export verification on `test`: `415` rays, `1,287` crossings, `0` inward rays.

> **Corrections (2026-12-19):** The `PHercParis4` ablation above was re-run after fixing an `eval.py` bug where a disconnected per-chord slab loop skipped chords of 3D chains (`z_span > 16`). Previously published numbers are superseded. With all 291 `dev` / 507 `test` chords evaluated, coverage increased across all modes (`M0`–`M3`). Qualitative conclusions still hold: `M3` achieves the lowest skip rate and highest segment purity while trading off coverage vs `M0`–`M2`. The 4-scroll grid sweeps (Section 4) and both unwrap diagnostics (Section 3) were re-run on the corrected code and reproduced identical counts, metrics, and export fingerprints.

![PHercParis4 held-out test comparison](docs/figures/phercparis4_test_compare_1.png)

### 2. Audit of Official `PHercParis4` `winding_inference` Store

Using `windcert.certify_store benchmark-official`, we compared `windcert` against the published `s3://vesuvius-challenge-open-data/PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/winding_inference` store (`winding_inference_crossings` v1, sharded `.npy` + `manifest.json`):
- **Global Store Audit:** `1,147,551` rays, `22,706,484` crossings, **`4,850` inward rays (`0.42%`)**.
- **Unguided Planar Slice (`z = 11500 ± 3`, 81 rays):** Out of `1,499` official raw steps, `769` passed `M1/M2` local validation, **`616` failed 2D holonomy**, and **`153`** survived into the certified store (`88` split segments, `241` crossings, `0` inward rays, fingerprint `186cc64f...`).
- **Held-Out Test Matched Rays:** Only `5` official rays intersected `≥ 2` held-out test GT points (1 of which was an inward ray); `windcert`'s unguided/chord certification delivers `58.8%` `dw=1` coverage at `99.2%` exact accuracy (`0.9915`). (With `covered == 0` on multi-wrap pairs, official raw/certified multi-wrap error metrics are reported as unscored `null` rather than `0.0`.)

### 3. Downstream Proof: Raw-CT Unwrapping & Fiber Visibility (`M0` vs `M3`)

To verify that higher constraint purity translates directly into better 3D spiral surface reconstructions (without waiting on GPU retraining), `windcert.unwrap_eval` solves a sparse regularized 2D Poisson winding field `w(y, x)` (`scipy.sparse.linalg.spsolve`) from `M0` vs `M3` constraints on matching 520×520 crops, anchors the iso-surface `w = target_w` onto a certified sheet crossing, and samples the raw CT volume directly along the reconstructed sheet:

| Scroll | Slice `z` & Crop `(y, x)` | Mode | Pairs | Surface Hit Rate | **Gap-Jump Fraction** (Events) | Pair RMSE | Wall / RSS |
|---|---|---|---|---|---|---|---|
| **`PHercParis4`** | `z=11500`, `y=[4690,5210), x=[5890,6410)` | `M0` | 368 | 50.57% | 23.43% (7) | 0.0310 | 5.40 s / 802.6 MB |
| **`PHercParis4`** | `z=11500`, `y=[4690,5210), x=[5890,6410)` | **`M3`** | **190** | **59.62%** | **8.37% (5)** | **0.0204** | **5.40 s / 802.6 MB** |
| **`PHerc0125`** | `z=10500`, `y=[4090,4610), x=[4690,5210)` | `M0` | 324 | 29.47% | 43.09% (5) | 0.0681 | 5.26 s / 722.6 MB |
| **`PHerc0125`** | `z=10500`, `y=[4090,4610), x=[4690,5210)` | **`M3`** | **138** | 28.25% | **14.31% (2)** | **0.0286** | **5.26 s / 722.6 MB** |

| `PHercParis4` Raw CT + Iso-Surface Fibers | `PHerc0125` (Grand Prize) Raw CT + Iso-Surface Fibers |
|---|---|
| ![PHercParis4 unwrapping and fibers](docs/figures/unwrap_phercparis4_ct_fibers.png) | ![PHerc0125 unwrapping and fibers](docs/figures/unwrap_pherc0125_ct_fibers.png) |

### 4. Four-Scroll Generalization Sweeps (`coordinate_scale_to_base = 1.0`, Grid Seeding)

All four sweeps ran end-to-end on CPU using normal-aligned 2D spatial grid seeding (`--seed-mode grid --grid-step 180 --ray-length 180`) with **zero** inward rays (`num_inward_rays == 0`) and verified sharded `.npy` + `manifest.json` / JSON exports:

| Scroll | Working Slice(s) `z` | Rays Cast | `M0` Steps | Local Valid | **Holo Certified** | Holo Rejected | Certified Segs / Crossings | Wall / RSS |
|---|---|---|---|---|---|---|---|---|
| **`PHercParis4`** | `11500` | 562 | 3985 | 2013 | **1639** | 374 | 707 / 2346 | 44.54 s / 1036.2 MB |
| **`PHerc0125`** | `10500` | 411 | 3032 | 941 | **576** | 365 | 389 / 965 | 120.24 s / 880.6 MB |
| **`PHerc0332`** | `4496, 4500, 4504` | 364 | 2511 | 1752 | **1346** | 406 | 521 / 1867 | 98.85 s / 684.8 MB |
| **`PHerc0800`** | `12000` | 734 | 5116 | 2746 | **2158** | 588 | 967 / 3125 | 197.63 s / 1023.1 MB |

| `PHercParis4` (`z=11500`) | `PHerc0125` (`z=10500`) |
|---|---|
| ![PHercParis4 z11500](docs/figures/phercparis4_z11500_compare.png) | ![PHerc0125 z10500](docs/figures/pherc0125_z10500_compare.png) |
| **`PHerc0332` (`z=4500`, 3-slice 3D)** | **`PHerc0800` (`z=12000`)** |
| ![PHerc0332 z4500](docs/figures/pherc0332_z4500_compare.png) | ![PHerc0800 z12000](docs/figures/pherc0800_z12000_compare.png) |

> **Proxy & RMSE Disclosure (`unwrap_eval.py`):** In the single 520×520 crop per scroll above, `pair_rmse` for both `w_m0` and `w_m3` is evaluated on `m3_pairs` (in-sample for `w_m3`), `target_w` is chosen from `m3_pairs`, and `gap_jump_fraction` uses the `lasagna` `cos < -0.35` trough proxy rather than raw CT intensity. Treat these unwrap numbers as directional diagnostics, not held-out proofs.

### 5. Official `ScrollPrize/villa` `fit_spiral.py` A100 GPU Integration (`PHercParis4`, `z ∈ [15000, 16000)`)

We executed a live 3-arm integration benchmark inside upstream `ScrollPrize/villa/spiral-fitting/fit_spiral.py` on an **NVIDIA A100 GPU** (`4,000` steps per arm, `0` non-finite gradient steps across all arms), holding out `relative_windings.json` (`2,189` GT pairs: `355` `dw=1`, `1,834` `dw ∈ [2, 10]`) completely outside `paris4_heldout.vcobj`:

| Arm | Rays / Z Coverage | `total_loss` | `sym_dirichlet` | `shell_outer_err` | `rel_valid_frac` | Internal `rel_resid` (w) | `dens_valid_frac` | Internal `dens_resid` (w) | Held-Out `dw=1` MAE (`≤0.25w`) | Held-Out `dw∈[2,10]` MAE (`≤0.25w`) | Held-Out All MAE (`p95`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`arm_a_official_raw`** | `108,348` rays (**100% of Z**) | 7.014 | 4.687 | 1.076 | 20.0% | 0.1900 | 23.1% | 0.0828 | **0.3096** (51.6%) | **0.7474** (25.5%) | **0.6764** (1.873) |
| **`arm_b_official_windcert`** | `1,933` rays (`7,374` crossings, 11 bands `z_stride=100`, `0` inward) | **5.730** | **3.800** | **0.988** | 36.1% | **0.0134** | 45.3% | **0.0107** | 0.3656 (42.5%) | 1.0125 (19.5%) | 0.9076 (2.633) |
| **`arm_c_pure_windcert`** | `7,410` segs (`30,331` crossings, 11 slices `z_step=100`, `0` inward) | 6.036 | 3.919 | 1.033 | **58.6%** | 0.0353 | **57.1%** | 0.0320 | 0.3493 (44.2%) | 0.9500 (20.3%) | 0.8526 (2.415) |

> **Transparent Coverage-vs-Purity Note:** To keep CPU S3 streaming bounded during Colab execution, Arms B & C sampled only **11 thin Z-bands spaced 100 slices apart** (`z = 15000, 15100, …, 16000`), leaving 100-slice blind gaps where the largest held-out GT chains sit (`z = 15333.6`, `z = 15376.2`, `z = 15059.6`). Both `windcert` arms plug directly into `fit_spiral.py` without code changes, eliminate inward rays, cut `total_loss`, `sym_dirichlet` distortion, and outer-shell error, raise Villa's valid relative-pair fraction **1.8×–2.9×**, and lower internal winding residuals **5.4×–14.1×** — **but held-out ground-truth MAE worsened** (`dw=1`: `0.3096 → 0.3656 / 0.3493`; all pairs: `0.6764 → 0.9076 / 0.8526`). Whether sparse Z sampling explains the worse held-out MAE is an **untested hypothesis** that requires a matched dense-Z experiment (matching Arm A's 100% Z coverage) to verify, runnable via [`notebooks/fit_spiral_windcert_benchmark.ipynb`](notebooks/fit_spiral_windcert_benchmark.ipynb).

![Official Villa fit_spiral.py A100 3-arm benchmark](docs/figures/villa_fit_spiral_ab_compare.png)

---

## Installation & Quickstart

```bash
git clone https://github.com/Raj037/windcert.git
cd windcert
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Run unit & contract tests (synthetic holonomy, lasagna decoder, export contract verification, CLI smoke, and store certification):

```bash
.venv/bin/pytest -v
```

### Generate Holonomy-Certified Constraints (`windcert` CLI)

```bash
# Default grid seeding in fit-level working coordinates (recommended for flattened scrolls)
.venv/bin/windcert --scroll PHercParis4 --z-slices 11500 --seed-mode grid \
  --grid-step 180 --ray-length 180 --out outputs/grid_phercparis4 --plot

# Multi-slice 3D run on PHerc0332
.venv/bin/windcert --scroll PHerc0332 --z-slices 4496,4500,4504 --seed-mode grid \
  --grid-step 180 --ray-length 180 --out outputs/grid_pherc0332_3d --plot
```

Outputs include:
- `<out>/winding_inference_crossings/` — Verified v1 sharded `.npy` + `manifest.json` store (`shard_0000/{ray_origin_zyx.npy, ray_step_zyx.npy, crossing_t.npy, crossing_level.npy, seed_winding.npy, crossing_offsets.npy}`, plus canonical SHA-256 `manifest.json`).
- `<out>/relative_windings.json` — Vesuvius `relative_windings.json` constraint pairs.
- `<out>/summary.json` — Counts, orientation checks, fingerprint, runtime, and peak RSS.

### Certify Existing `winding_inference_crossings` Stores

```bash
# Audit & certify any local winding_inference_crossings v1 store (sharded .npy + manifest.json)
.venv/bin/python -m windcert.certify_store certify \
  --scroll PHercParis4 --store outputs/grid_phercparis4/winding_inference_crossings \
  --z-min 11495 --z-max 11505 --out outputs/re_certified_paris4

# Reproduce the official S3 PHercParis4 benchmark
.venv/bin/python -m windcert.certify_store benchmark-official \
  --audit-z 11500 --audit-max-rays 100
```

### Run Held-Out Ablations & Raw-CT Unwrapping Proof

```bash
# Held-out PHercParis4 test ablation (requires scripts/calibrate_paris4.py first)
.venv/bin/python scripts/calibrate_paris4.py
.venv/bin/python -m windcert.eval --scroll PHercParis4 --split test

# Sparse 2D Poisson unwrap + real CT fiber texture comparison (M0 vs M3)
.venv/bin/python -m windcert.unwrap_eval --scroll PHercParis4 --z-mid 11500 \
  --y-center 4950 --x-center 6150 --crop-half 260 --z-half 24
```

### Colab / Kaggle GPU Spiral-Fit A/B Benchmark

To benchmark full 3D `ScrollPrize/villa` `fit_spiral.py` optimization on an A100/L4/T4 GPU across three controlled arms on held-out `PHercParis4` (`z ∈ [15000, 16000)`, evaluated against `41` held-out human GT chains via `scripts/eval_villa_checkpoint.py`):
- **`arm_a_official_raw`:** Official S3 `PHercParis4` `winding_inference` (raw neural rays)
- **`arm_b_official_windcert`:** Official store certified by `windcert.certify_store certify`
- **`arm_c_pure_windcert`:** Zero-GPU-training constraints generated directly from `surface_m7` + `lasagna`

Open [`notebooks/fit_spiral_windcert_benchmark.ipynb`](notebooks/fit_spiral_windcert_benchmark.ipynb) and run top-to-bottom after setting `WINDCERT_REPO_URL`.

---

## Repository Structure

```text
windcert/
├── LICENSE                         # MIT License
├── pyproject.toml                  # Package config & pytest settings (zarr<3, numpy<2)
├── SPEC.md                         # Contract specification (lasagna, M0-M3, winding_inference_crossings v1 schema)
├── SUBMISSION.md                   # Ready-to-paste December 2026 Monthly Progress Prize brief
├── notebooks/
│   └── fit_spiral_windcert_benchmark.ipynb  # Colab/Kaggle A100 3-arm Villa fit_spiral.py A/B notebook
├── scripts/
│   ├── calibrate_paris4.py         # Downloads PHercParis4 GT & freezes Z split (z=10648.7)
│   └── eval_villa_checkpoint.py    # Evaluates & compares Villa checkpoints on held-out GT chains
├── src/windcert/
│   ├── scrolls.py                  # Scroll registry (PHercParis4, PHerc0125, PHerc0332, PHerc0800)
│   ├── io.py                       # DiskCachedS3Store, native-scale SlabData samplers, decoders
│   ├── crossings.py                # M0-M3 crossing detector, outward ray selector
│   ├── holonomy.py                 # Vectorized transverse sheet linking & 2D plaquette holonomy
│   ├── export.py                   # Sharded .npy + SHA-256 manifest + relative_windings.json exporter
│   ├── eval.py                     # Held-out M0-M3 chain & chord ablation evaluator
│   ├── cli.py                      # Main `windcert` CLI (grid & radial seeding + plotting)
│   ├── certify_store.py            # External store certifier + official winding_inference audit
│   └── unwrap_eval.py              # Sparse 2D winding-field solver + raw CT fiber renderer
├── tests/
│   ├── test_lasagna_decode.py
│   ├── test_synthetic_holonomy.py
│   ├── test_export_contract.py
│   ├── test_cli_smoke.py
│   ├── test_certify_store.py
│   └── test_eval_villa_checkpoint.py
└── docs/figures/                   # Verified comparison, official audit, and raw-CT fiber PNGs
```
