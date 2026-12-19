# Spec: `windcert` — Holonomy-Certified Relative-Winding Constraint Generator

## Objective
Build a lightweight, CPU-only, OME-Zarr streaming tool (`windcert`) that generates **high-precision, holonomy-certified relative-winding constraints** for Herculaneum scroll diffeomorphic spiral fitting (`ScrollPrize/villa/spiral-fitting`), targeting the **December 2026 Vesuvius Challenge Monthly Progress Prize**.

Instead of relying on single-ray peak counting (which suffers from sheet skips in gaps, double-peaks, and Y-junction sheet mergers), `windcert` fuses:
1. Normal-aligned radial ray casting using `lasagna` sheet normals (`nx`, `ny`, `nz`) and `umbilicus` geometry,
2. Multi-cue local step validation using `surface_m7` probabilities, `lasagna` `grad_mag` phase-density line integrals ($\Delta\Phi \approx 1$), and `lasagna` `cos` phase signals, and
3. **Transverse 2D/3D Plaquette Holonomy Certification**: casting parallel ray bundles, linking adjacent crossings along continuous high-probability sheet ridges, and accepting only radial steps supported by zero-holonomy elementary 4-cycles with zero conflicting cycles.

Success looks like:
- Reducing sheet-skip and multi-wrap $\Delta w$ errors among retained constraints on held-out `PHercParis4` `spiral-input` ground truth (`relative_windings.json`) compared to single-ray baselines (`M0`, `M1`, `M2`), while explicitly reporting the coverage-vs-accuracy trade-off and any downstream `fit_spiral.py` trade-offs.
- Exporting byte-exact `winding_inference_crossings` v1 stores (verified against `ScrollPrize/villa/spiral-fitting/winding_supervision.py` schema & `ray_orientation == +1`, failing closed on non-finite coordinates, zero-length steps, or corrupt offsets) and VC3D `relative_windings.json` files.
- Streaming thin slabs from `s3://vesuvius-challenge-open-data/` on an 8 GB Apple M1 Mac without loading full 3D volumes into RAM.

## Authoritative Sources
- Lasagna decoding & dense spacing/normal math:
  - `https://github.com/ScrollPrize/villa/blob/main/spiral-fitting/losses.py` (lines 988–999, 1132, 1174–1193)
- `winding_inference_crossings` v1 store & `ray_orientation` contract:
  - `https://github.com/ScrollPrize/villa/blob/main/spiral-fitting/winding_supervision.py` (lines 18–260)
  - `https://github.com/ScrollPrize/villa/blob/main/vesuvius/src/vesuvius/neural_tracing/winding_models/legacy/winding_model_9um/export_spiral_supervision.py`
- `umbilicus.json` interpolation:
  - `https://github.com/ScrollPrize/villa/blob/main/spiral-fitting/umbilicus.py`
- `PHercParis4` `spiral-input` ground truth & conventions:
  - `https://scrollprize.org/data_datasets`
  - `https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/`
  - `https://github.com/ScrollPrize/villa/blob/main/scrollprize.org/docs/39_winding_annotations.md`
- Monthly Progress Prize rules & judging criteria:
  - `https://scrollprize.org/prizes`

## Tech Stack
- **Language:** Python 3.12 (`>=3.11`)
- **Core Libraries:** `numpy>=1.26,<2.0`, `scipy>=1.13`, `zarr>=2.18,<3`, `numcodecs>=0.12,<0.16`, `s3fs>=2024.3`, `fsspec>=2024.3`, `matplotlib>=3.8`, `pillow>=10.0`
- **Testing:** `pytest>=7.4`
- **Target Hardware:** Apple M1 (8 GB RAM, CPU-only); no CUDA/PyTorch dependency required for core pipeline.

## Commands
- Setup venv: `.venv/bin/python -m pip install -e ".[dev]"`
- Run tests: `.venv/bin/pytest -v`
- Empirical calibration: `.venv/bin/python scripts/calibrate_paris4.py`
- Run ablation benchmark: `.venv/bin/python -m windcert.eval --scroll PHercParis4 --split test`
- Generate & export constraints: `.venv/bin/python -m windcert.cli --scroll PHercParis4 --z-start <z0> --z-end <z1> --out outputs/<run>`
- Audit/certify existing store: `.venv/bin/python -m windcert.certify_store certify --scroll <SCROLL> --store <STORE_DIR> --z-min <z0> --z-max <z1> --out outputs/<run>`
- Official store benchmark: `.venv/bin/python -m windcert.certify_store benchmark-official --audit-z 11500 --audit-max-rays 400`
- Evaluate `fit_spiral.py` checkpoint vs held-out GT: `.venv/bin/python scripts/eval_villa_checkpoint.py ...`
- Unwrap contour evaluation proxy: `.venv/bin/python -m windcert.unwrap_eval ...`

## Project Structure
```text
windcert/
├── SPEC.md
├── README.md
├── pyproject.toml
├── tasks/
│   ├── plan.md
│   └── todo.md
├── src/windcert/
│   ├── __init__.py
│   ├── scrolls.py      # Public S3 volume, surface, lasagna, and umbilicus registry
│   ├── io.py           # Lazy OME-Zarr S3 slab streaming, disk chunk cache, decoders
│   ├── crossings.py    # Normal-aligned ray generation, sub-voxel peak & phase cues
│   ├── holonomy.py     # Transverse ridge linking & 2D/3D plaquette holonomy certification
│   ├── export.py       # winding_inference_crossings v1 + relative_windings.json + verifier
│   ├── eval.py         # M0/M1/M2/M3 ablation evaluator & diagnostic figure generator
│   ├── certify_store.py # External winding_inference_crossings auditor, holonomy certifier & official benchmark
│   ├── unwrap_eval.py  # Unwrap contour / in-sample pair proxy evaluator
│   └── cli.py          # End-to-end CLI entrypoint
├── scripts/
│   ├── calibrate_paris4.py
│   └── eval_villa_checkpoint.py # Pure-Python held-out GT scorer & 3-arm comparison plotter
├── tests/
│   ├── test_lasagna_decode.py
│   ├── test_synthetic_holonomy.py
│   ├── test_export_contract.py
│   └── test_eval_villa_checkpoint.py
├── data/               # Gitignored: GT JSONs & cached S3 chunks
└── outputs/            # Gitignored: ablation reports, figures, exported stores
```

## Code Style & Coordinate Conventions
- Type-annotated Python 3.12, pure NumPy/SciPy vectorized array math.
- Explicit coordinate-order suffixes on every position/shape/vector variable:
  - `_zyx` for OME-Zarr arrays, `lasagna` normals `[nz, ny, nx]`, and `winding_inference_crossings`.
  - `_xyz` for `relative_windings.json` (`p: [x, y, z]`) and `umbilicus.json` (`x, y, z`).
  - `_l2` / `_l4` / `_base` suffixes whenever mixing resolution levels (`scaledown = 2` vs `3` vs `4`).
- Example style:
```python
def decode_lasagna_normal_zyx(nx_u8: np.ndarray, ny_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode uint8 lasagna normals to unit zyx vectors and validity mask."""
    valid = (nx_u8 != 0) | (ny_u8 != 0)
    nx = (nx_u8.astype(np.float32) - 128.0) / 127.0
    ny = (ny_u8.astype(np.float32) - 128.0) / 127.0
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, None))
    vec_zyx = np.stack([nz, ny, nx], axis=-1)
    norm = np.linalg.norm(vec_zyx, axis=-1, keepdims=True)
    vec_zyx = np.divide(vec_zyx, np.maximum(norm, 1e-8))
    return vec_zyx, valid
```

## Testing Strategy
- `tests/test_lasagna_decode.py`: Exact match against `losses.py` decoding & line-integral scaling across `scaledown` levels.
- `tests/test_synthetic_holonomy.py`: Synthetic deformed spiral volumes with controlled anomalies (single-ray missed sheet, Y-junction merger, double-peak, compressed gap) verifying 100% anomaly rejection by plaquette holonomy.
- `tests/test_export_contract.py`: Exact `winding_inference_crossings` v1 fingerprint/SHA-256/dtype/shape verification, `ray_orientation == +1`, and `relative_windings.json` schema validation.
- Real-data validation: Strict deterministic dev/test split on `PHercParis4` `relative_windings.json` (no tuning on held-out test chains).

## Boundaries
- **Always:** Keep memory footprint bounded (< 2 GB RSS on M1); verify S3/Zarr coordinates and resolution levels dynamically from metadata; run `pytest` after edits; keep dev/test splits leak-free.
- **Ask first:** Adding PyTorch or heavy compiled dependencies; modifying `SPEC.md` contracts; publishing or submitting any external form/PR.
- **Never:** Load entire multi-TB volumes into RAM; tune hyperparameters on the held-out test split; commit `data/` or `outputs/` artifacts to git; weaken tests or suppress errors.

## Success Criteria
1. All unit & synthetic holonomy tests pass (`pytest -v`).
2. Calibration on `PHercParis4` confirms coordinate alignment and `grad_mag` $\Delta\Phi \approx 1.0$ per wrap.
3. On held-out `PHercParis4` GT chains, `M3` (`WindCert`) reduces sheet-skip / integer $\Delta w$ errors among retained constraints compared to `M0`–`M2` while explicitly disclosing the accompanying coverage drop and maintaining `num_inward_rays == 0`.
4. Exports pass strict `winding_inference_crossings` v1 and `relative_windings.json` contract checks (including finiteness, non-zero step length, and checksum verification).
