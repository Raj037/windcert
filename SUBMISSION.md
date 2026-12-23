# Vesuvius Challenge — December 2026 Monthly Progress Prize Submission Packet

> **Submission Portal:** https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform  
> **Target Deadline:** December 31, 2026 (Monthly Progress Prize, `$250–$20,000` tiers)  
> **Target Open Problem:** #5 — Automated Relative-Winding Annotations / Spiral Fit  
> **License:** MIT (`LICENSE`)

---

## 1. Ready-to-Paste Google Form Answers

### Project Title
`windcert: Holonomy-Certified Relative-Winding Constraint Generator & External Store Auditor for Spiral Fitting`

### Short Summary / Pitch (1 Paragraph)
`windcert` is an open-source (MIT), CPU-only tool that upgrades noisy neural winding-field (`lasagna`) and sheet-segmentation (`surface_m7`) predictions—or existing `winding_inference_crossings` v1 stores (sharded `.npy` + `manifest.json`)—into topologically consistent relative-winding constraints without GPU retraining. By replacing arbitrary ray directions with umbilicus-outward normal-aligned grids, gating inter-sheet transitions on projected winding advance (`Δφ_proj ∈ [0.55, 1.45]`) and physical troughs (`cos(2πw) ≤ 0.25`), and enforcing discrete 2D transverse holonomy (`∮ Δw = 0` around surface-linked plaquettes), `windcert` cuts multi-wrap (`dw ∈ [2, 10]`) skip rates by **4.9×** (`1.99%` → `0.41%`; mostly driven by 1D `grad_mag` windowing `M1` at `0.48%`, with 2D holonomy `M3` removing 1 extra skip pair) and raises segment purity to **`97.6%`** on held-out `PHercParis4` chains (`178` chains / `507` straight chords), trading off coverage (`dw=1`: `74.2% → 58.8%`; `dw∈[2,10]`: `78.2% → 51.5%`). Auditing the official `PHercParis4` `winding_inference` (`winding_inference_crossings` v1) store exposes **`4,850` inward rays (`0.42%`)** globally and rejects **`616 / 769`** locally valid slice steps via 2D holonomy. On single 520×520 directional unwrap diagnostics with matched physical sheet anchors (using a `cos < -0.35` trough proxy, `m3_pairs` RMSE, and `±1.5 vx` Z normal snapping), `windcert`-certified constraints cut **gap-jump proxy fraction by 2.4× on `PHercParis4`** (`19.85%` → `8.37%`) and **1.8× on unread Grand Prize scroll `PHerc0125`** (`25.37%` → `14.31%`), across 4 scrolls (`PHercParis4`, `PHerc0125`, `PHerc0332`, `PHerc0800`).

### Technical Methodology & Key Findings (Detailed Response)
1. **Calibrated Failure Diagnosis on `PHercParis4`:**
   - Using human-annotated chains from `dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/` split cleanly by Z (`z_split = 10648.7`: 76 `dev` chains `z ∈ [6528.3, 10614.8]`, 178 held-out `test` chains `z ∈ [10652.4, 17252.6]`), we calibrated `lasagna` + `surface_m7` physics (`dev` medians: `Δφ_proj = 1.067` for `dw=1`, `cos @ GT = +0.719`, `cos min = -0.854`, `|n · ray_dir| = 0.945`).
   - **Air-Gap Artifact Discovery:** Direct inspection of raw CT (`20260411134726-2.400um-0.2m-78keV-masked.zarr/2`) confirmed that wide delaminations (`CT = 30–35` vs `97–145` papyrus) trigger smooth periodic oscillations in `lasagna`'s `cos(2πw)` channel. Accordingly, `windcert` keeps `use_cos_rescue=False` and requires `surface_m7` evidence plus physical phase validation.
2. **`M0` → `M3` Filter & Holonomy Certification:**
   - `M1`: Projected phase window `Δφ_proj ∈ [0.55, 1.45]`.
   - `M2`: Inter-sheet valley `cos ≤ 0.25` + non-grazing surface normal (`|n · ray_dir| ≥ 0.45`; outward orientation enforced by callers/`export.py`).
   - `M3`: Vectorized transverse tracing along `surface_m7` components across offset rays (`±Δu`), certifying steps only when closed 2D plaquettes have zero net holonomy defect.
3. **Held-Out `PHercParis4` Test Benchmark (178 chains, 507 straight chords):**
   - `M0` (raw): 467 segs | `dw=1` 74.2% cov / 98.8% exact (`0.11%` sign err) | `dw∈[2,10]` 78.2% cov / 94.1% exact / **1.99% skip** / 0.064 MAE | 95.1% seg purity.
   - `M1` (1D `grad_mag` window): 442 segs | `dw=1` 64.1% cov / 99.0% exact | `dw∈[2,10]` 59.7% cov / 97.2% exact / **0.48% skip** (4 pairs) / 0.029 MAE | 96.8% seg purity.
   - **`M3` (`windcert`)**: 415 segs | `dw=1` 58.8% cov / **99.2% exact** (`0.9915`, `0.0%` sign err) | `dw∈[2,10]` 51.5% cov / **97.1% exact** (`0.9711`) / **0.41% skip** (3 pairs) / **0.029 MAE** | **97.6% seg purity** (`1.482 s` algo time; `415` rays / `1,287` crossings / `0` inward).
   - *Corrections & attribution (2026-12-22):* Re-run with signed direction checking (`M0` had 1 reversed `dw=1` pair; `M1`–`M3` had `0`). `consecutive_dw1.skip_rate` is `0.0%` by construction under 1-to-1 matching (`ca != cb ⇒ |pdw| ≥ 1`). Most of the multi-wrap skip drop comes from `M1` (`1.99% → 0.48%`); adding 2D holonomy (`M2 → M3`) removes 1 extra skip pair (`4 → 3`) and lifts purity (`97.3% → 97.6%`) while reducing coverage (`-6.0 pp`), slightly raising MAE (`0.027 → 0.029`), and increasing algo time (`0.267 s → 1.482 s`). The 4-scroll sweeps and official store audit reproduced identical counts and export fingerprints.
4. **Audit of Official `PHercParis4` `winding_inference` Store (`benchmark-official`):**
   - Inspected `s3://vesuvius-challenge-open-data/PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/winding_inference` (`1,147,551` rays, `22,706,484` crossings): detected **`4,850` inward rays (`0.42%`)**.
   - On an 81-ray planar slice (`z = 11500 ± 3`), `769 / 1499` official steps pass `M1/M2`, and **`616` fail 2D holonomy**, leaving **`153`** topologically certified steps with `0` inward rays.
   - Coordinate discovery: official `winding_inference` uses fit-level working coordinates (`|ray_step_zyx| == 1.000`, `z ∈ [7321, 17685]`); `windcert` matches this convention (`coordinate_scale_to_base = 1.0`) for drop-in compatibility.
5. **Directional Downstream Diagnostic — Raw-CT Unwrapping & Fiber Texture (`unwrap_eval`, gauge-matched):**
   - With both `w_m0` and `w_m3` anchored at the same physical interior sheet pixel (removing center-pixel gauge bias; proxy `cos < -0.35`, in-sample `m3_pairs` RMSE, `±1.5 vx` Z normal snapping):
     - `PHercParis4` (`z=11500`, 520×520): gap-jump proxy `19.85%` (6 events) → **`8.37%`** (5 events, **2.4×** lower), Hit Rate `48.61%` → **`59.62%`**, Pair RMSE `0.0310` → **`0.0204`**.
     - `PHerc0125` (`z=10500`, 520×520): gap-jump proxy `25.37%` (4 events) → **`14.31%`** (2 events, **1.8×** lower), Pair RMSE `0.0681` → **`0.0286`** (Hit Rate `38.97%` `M0` vs `28.25%` `M3`).
6. **Multi-Scroll CPU Generalization (`--seed-mode grid`):**
   - Verified on `PHercParis4` (707 segs / 2346 crossings, 44.5 s), `PHerc0125` (389 / 965, 120.2 s), `PHerc0332` 3-slice 3D (521 / 1867, 98.9 s), and `PHerc0800` (967 / 3125, 197.6 s), all with `num_inward_rays == 0` and SHA-256 verified manifests.
7. **Official `ScrollPrize/villa` `fit_spiral.py` A100 GPU Validation (`PHercParis4`, `z ∈ [15000, 16000)`, 4,000 steps, 0 NaNs):**
   - All 3 arms ran end-to-end inside upstream `fit_spiral.py` (with `relative_windings.json` strictly excluded from `.vcobj`):
     - `arm_a_official_raw` (`108,348` full-Z rays): `total_loss=7.014`, `sym_dirichlet=4.687`, `shell_outer_err=1.076`, `rel_valid_frac=20.0%`, internal `rel_resid=0.1900`, held-out MAE `0.6764` (`dw=1`: `0.3096`, `dw∈[2,10]`: `0.7474`).
     - `arm_b_official_windcert` (`1,933` rays, 11 thin bands `z_stride=100`, `0` inward): `total_loss=5.730`, `sym_dirichlet=3.800`, `shell_outer_err=0.988`, `rel_valid_frac=36.1%`, internal `rel_resid=0.0134` (**14.1× lower**), held-out MAE `0.9076` (`dw=1`: `0.3656`, `dw∈[2,10]`: `1.0125`).
     - `arm_c_pure_windcert` (`7,410` segs, 11 slices `z_step=100`, `0` inward): `total_loss=6.036`, `sym_dirichlet=3.919`, `shell_outer_err=1.033`, `rel_valid_frac=58.6%` (**2.9× higher**), internal `rel_resid=0.0353` (**5.4× lower**), held-out MAE `0.8526` (`dw=1`: `0.3493`, `dw∈[2,10]`: `0.9500`).
   - *Sparse-Z coverage & omitted-metric caveats:* In this bounded Colab run, Arms B & C only sampled 11 Z-bands (`z_stride=100`), leaving 100-slice gaps covering major held-out GT chains (`z=15333.6`, `z=15376.2`, `z=15059.6`). **`dense_normals_loss` also worsened** (`1.760` [Arm A] → `1.869` [Arm B] / `2.009` [Arm C]), and `abs_winding_loss == 0.0` across all 3 arms in the saved JSON. Whether sparse Z sampling accounts for Arm A's lower raw held-out MAE is an **untested hypothesis** that requires a matched dense-Z experiment to confirm.

### Links to Repository & Key Artifacts
- GitHub Repository: https://github.com/Raj037/windcert
- Key Figures (embedded in `README.md`):
  - `docs/figures/paris4_vs_official_winding_model.png`
  - `docs/figures/villa_fit_spiral_ab_compare.png`
  - `docs/figures/unwrap_phercparis4_ct_fibers.png`
  - `docs/figures/unwrap_pherc0125_ct_fibers.png`
  - `docs/figures/phercparis4_z11500_compare.png`, `docs/figures/pherc0125_z10500_compare.png`, `docs/figures/pherc0332_z4500_compare.png`, `docs/figures/pherc0800_z12000_compare.png`
- Colab GPU Benchmark Notebook: `notebooks/fit_spiral_windcert_benchmark.ipynb`

---

## 2. Vesuvius Challenge Discord Post Draft

> Sharing a CPU-only open-source tool **`windcert`** (MIT) targeting Open Problem #5 (Automated Relative-Winding Annotations / Spiral Fit)!
>
> Instead of retraining a 3D winding network, `windcert` turns `lasagna` + `surface_m7` fields (or an existing `winding_inference_crossings` v1 store) into **holonomy-certified** constraints by:
> 1. Enforcing umbilicus-outward normal-aligned seeding (`num_inward_rays == 0`),
> 2. Checking ray-projected `Δφ_proj ∈ [0.55, 1.45]` + inter-sheet `cos ≤ 0.25` (never rescuing gaps where CT is air!), and
> 3. Closing discrete 2D surface-linked plaquettes (`∮ Δw = 0`).
>
> Key numbers:
> - **4.9× lower multi-wrap (`dw∈[2,10]`) skip rate** on held-out `PHercParis4` (`1.99% → 0.41%`; mostly from `M1` 1D `grad_mag` at `0.48%`, with 2D holonomy `M3` removing 1 extra skip pair and lifting purity to `97.6%`, `1.482 s` algo time on CPU), trading coverage (`dw=1`: `74.2% → 58.8%`; `dw∈[2,10]`: `78.2% → 51.5%`).
> - Auditing official `PHercParis4` `winding_inference` found **4,850 inward rays (`0.42%`)** globally and filtered `769` local-valid slice steps down to `153` holonomy-certified steps.
> - Gauge-matched directional unwrap diagnostics (using a `cos < -0.35` trough proxy) cut **gap-jump proxy fraction 2.4× on `PHercParis4`** (`19.9% → 8.4%`) and **1.8× on `PHerc0125`** (`25.4% → 14.3%`).
> - Cleanly generalizes across `PHercParis4`, `PHerc0125`, `PHerc0332` (2D per slice), and `PHerc0800`.
> - Tested live on an **A100 inside upstream `ScrollPrize/villa` `fit_spiral.py`** (4,000 steps, 0 NaNs): cuts `total_loss` (`7.014 → 5.730`), distortion (`4.687 → 3.800`), and internal winding residual (**5.4×–14.1× lower**), while raising valid pair fraction (**1.8×–2.9× higher**). **Trade-off:** Under the sparse 11-band Z-sampling (`z_stride=100`) Colab run, held-out GT MAE worsened (`dw=1`: `0.3096 → 0.3656 / 0.3493`; all pairs: `0.6764 → 0.9076 / 0.8526`) and `dense_normals_loss` worsened (`1.760 → 1.869 / 2.009`); a matched dense-Z experiment is needed to separate sampling density from filtering.
>
> Repo: https://github.com/Raj037/windcert — feedback & PRs welcome!
