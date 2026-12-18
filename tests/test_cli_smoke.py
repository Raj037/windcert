"""Smoke tests for WindCert CLI sweep (grid & radial modes) and plotting using a mocked ScrollReader."""

from __future__ import annotations

import json
import numpy as np
from scipy.interpolate import interp1d

from windcert import cli
from windcert.io import SlabData


class _FakeScrollReader:
    def __init__(self, *args, **kwargs) -> None:
        self.spec = type("Spec", (), {"name": "SYNTH", "voxel_size_working_um": 9.6})()
        self.base_per_working = 4
        self.working_scaledown = 2
        self.working_shape_zyx = (16, 160, 160)
        self._las_scaledown = {"grad_mag": 2}
        self._las_arrays = {"grad_mag": np.ones((16, 160, 160), dtype=np.uint8) * 10}
        self.z_to_umbilicus_yx = interp1d(
            [0.0, 15.0], [[80.0, 80.0], [80.0, 80.0]], axis=0, fill_value="extrapolate"
        )

    def read_slab(self, z0_w, z1_w, y0_w=None, y1_w=None, x0_w=None, x1_w=None) -> SlabData:
        z0 = max(0, z0_w)
        z1 = min(16, z1_w)
        y0 = 0 if y0_w is None else max(0, y0_w)
        y1 = 160 if y1_w is None else min(160, y1_w)
        x0 = 0 if x0_w is None else max(0, x0_w)
        x1 = 160 if x1_w is None else min(160, x1_w)

        zz, yy, xx = np.meshgrid(
            np.arange(z0, z1, dtype=np.float32),
            np.arange(y0, y1, dtype=np.float32),
            np.arange(x0, x1, dtype=np.float32),
            indexing="ij",
        )
        dy = yy - 80.0
        dx = xx - 80.0
        r = np.hypot(dy, dx)
        spacing = 12.0
        w = (r - 24.0) / spacing
        in_scroll = (r >= 22.0) & (r <= 74.0)
        surf = np.where(in_scroll & (np.abs(w - np.round(w)) * spacing <= 1.4), 1.0, 0.0).astype(np.float32)
        cos_f = np.cos(2.0 * np.pi * w).astype(np.float32)
        gm_d = np.where(in_scroll, 1.0 / spacing, 0.0).astype(np.float32)
        r_safe = np.maximum(r, 1e-6)
        n_zyx = np.stack([np.zeros_like(r), dy / r_safe, dx / r_safe], axis=-1).astype(np.float32)
        n_zyx[~in_scroll] = 0.0
        return SlabData(
            scroll="SYNTH",
            z0_working=z0,
            z1_working=z1,
            y0_working=y0,
            y1_working=y1,
            x0_working=x0,
            x1_working=x1,
            working_shape_zyx=self.working_shape_zyx,
            base_per_working_voxel=4.0,
            surface_prob=surf,
            grad_mag_density=gm_d,
            grad_mag_valid=in_scroll,
            normal_zyx=n_zyx,
            normal_valid=in_scroll,
            cos_field=cos_f,
            z_to_umbilicus_yx=self.z_to_umbilicus_yx,
        )


def test_cli_run_scroll_sweep_radial_smoke(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "ScrollReader", _FakeScrollReader)
    out_dir = tmp_path / "cli_radial"
    summary = cli.run_scroll_sweep(
        "SYNTH",
        [8],
        seed_mode="radial",
        num_angles=12,
        r_min=20.0,
        r_max_override=76.0,
        out_dir=out_dir,
        plot=True,
        cache_root=tmp_path / "cache",
    )
    assert summary["seed_mode"] == "radial"
    assert summary["certified_segments"] >= 10
    assert summary["num_inward_rays"] == 0
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "relative_windings.json").is_file()
    assert (out_dir / "winding_inference_crossings" / "manifest.json").is_file()
    assert (out_dir / "figures" / "synth_z8_compare.png").is_file()


def test_cli_run_scroll_sweep_grid_smoke(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "ScrollReader", _FakeScrollReader)
    out_dir = tmp_path / "cli_grid"
    summary = cli.run_scroll_sweep(
        "SYNTH",
        [8],
        seed_mode="grid",
        grid_step=30,
        ray_length=50.0,
        r_min=24.0,
        r_max_override=72.0,
        out_dir=out_dir,
        plot=True,
        cache_root=tmp_path / "cache",
    )
    assert summary["seed_mode"] == "grid"
    assert summary["certified_segments"] >= 4
    assert summary["num_inward_rays"] == 0
    rw = json.loads((out_dir / "relative_windings.json").read_text())
    assert len(rw["collections"]) == summary["certified_segments"]
