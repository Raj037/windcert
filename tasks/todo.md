# Task Checklist (`windcert`)

- [x] Step 1: Create project layout, `.gitignore`, `pyproject.toml`, `.venv`
- [x] Step 2: Author `SPEC.md`, `tasks/plan.md`, `tasks/todo.md`
- [x] Step 3: Download `PHercParis4` GT, implement `scrolls.py` & `io.py`, run `scripts/calibrate_paris4.py`
- [x] Step 4: Implement `crossings.py`, `holonomy.py`, `export.py` and pass `pytest -v`
- [x] Step 5: Implement `eval.py` and run `PHercParis4` dev + held-out test ablation (`M0`–`M3`)
- [x] Step 6: Build `cli.py` with local normal-aligned 2D grid seeding & run 4-scroll sweeps (`PHercParis4`, `PHerc0125`, `PHerc0332`, `PHerc0800`)
- [x] Step 7: Build `certify_store.py` & benchmark against official S3 `PHercParis4` `winding_inference`
- [x] Step 8: Build `unwrap_eval.py` & verify sparse 2D unwrapping + raw-CT fiber renders on `PHercParis4` and `PHerc0125`
- [x] Step 9: Create Colab/Kaggle GPU spiral-fit benchmark notebook (`notebooks/fit_spiral_windcert_benchmark.ipynb`), add `LICENSE`, `SUBMISSION.md`, and refresh `docs/figures/` + `README.md`
- [x] Step 10: Run final `pytest -v`, verify clean `git status` (no `data/` or `outputs/`), and create local git commit
