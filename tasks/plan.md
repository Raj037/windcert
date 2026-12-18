# Execution Plan (`windcert`)

1. **Step 1 — Bootstrap Project & Isolated `.venv`**: Directory structure, `.gitignore`, `pyproject.toml`, `git init`, Python 3.12 `.venv` with `numpy`, `scipy`, `zarr>=2.18,<3`, `numcodecs`, `s3fs`, `fsspec`, `matplotlib`, `pillow`, `pytest`.
2. **Step 2 — Write Spec & Task Tracking**: `SPEC.md`, `tasks/plan.md`, `tasks/todo.md`.
3. **Step 3 — Download `PHercParis4` GT & Calibrate on Real S3 Data**: Fetch `umbilicus.json` and `relative_windings.json`; implement `scrolls.py` & `io.py`; run `scripts/calibrate_paris4.py` to empirically verify coordinate alignment, `grad_mag` line-integral scale, `_cos` encoding, chain planarity, and lock a deterministic dev/test split.
4. **Step 4 — Core Algorithm & Unit Tests**: Implement `crossings.py`, `holonomy.py`, `export.py`, and unit/synthetic/contract tests in `tests/`. Verify `pytest -v`.
5. **Step 5 — Real-Data Ablation Benchmark (`PHercParis4`)**: Implement `eval.py` comparing `M0`, `M1`, `M2`, and `M3` (`WindCert`) on dev and held-out test GT chains; save `outputs/paris4_ablation.json` and XY cross-section diagnostic figures.
6. **Step 6 — Planning Review Hand-Back**: Hand back for review before multi-scroll runs (`PHerc0125`, `PHerc0332`, `PHerc0800`) and submission packaging.
