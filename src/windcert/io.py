"""Lazy anonymous S3 OME-Zarr slab streaming, disk chunk cache, and Lasagna/umbilicus decoders."""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from dataclasses import dataclass
import json
from pathlib import Path
import resource
import sys
from typing import Any

import numpy as np
import s3fs
from scipy import ndimage as ndi
from scipy.interpolate import interp1d
import zarr

from .scrolls import ScrollSpec, get_scroll_spec


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB on both macOS (bytes) and Linux (KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(float(ru.ru_maxrss) / divisor, 1)


class DiskCachedS3Store(zarr.storage.BaseStore):
    """Read-only zarr store backed by anonymous S3 with an atomic local disk cache."""

    def __init__(self, s3_prefix: str, cache_dir: Path, fs: s3fs.S3FileSystem) -> None:
        self.s3_prefix = s3_prefix.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fs = fs

    def _cache_path(self, key: str) -> Path:
        safe = key.lstrip("/")
        return self.cache_dir / safe

    def __getitem__(self, key: str) -> bytes:
        path = self._cache_path(key)
        if path.is_file():
            return path.read_bytes()
        s3_path = f"{self.s3_prefix}/{key.lstrip('/')}"
        try:
            data = self.fs.cat_file(s3_path)
        except FileNotFoundError as exc:
            raise KeyError(key) from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return data

    def getitems(self, keys: list[str], *, contexts: Any = None) -> dict[str, bytes]:
        """Batch-fetch missing keys concurrently from anonymous S3 (zarr v2 BaseStore API)."""
        out: dict[str, bytes] = {}
        missing: list[str] = []
        for k in keys:
            p = self._cache_path(k)
            if p.is_file():
                out[k] = p.read_bytes()
            else:
                missing.append(k)
        if missing:
            s3_paths = [f"{self.s3_prefix}/{k.lstrip('/')}" for k in missing]
            fetched = self.fs.cat(s3_paths, on_error="return")
            for k, s3_p in zip(missing, s3_paths):
                val = fetched.get(s3_p)
                if isinstance(val, Exception) or val is None:
                    continue
                p = self._cache_path(k)
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_name(f"{p.name}.tmp")
                tmp.write_bytes(val)
                tmp.replace(p)
                out[k] = val
        return out

    def __setitem__(self, key: str, value: bytes) -> None:
        raise NotImplementedError("Read-only store")

    def __delitem__(self, key: str) -> None:
        raise NotImplementedError("Read-only store")

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if self._cache_path(key).is_file():
            return True
        return self.fs.exists(f"{self.s3_prefix}/{key.lstrip('/')}")


def decode_lasagna_normal_zyx(
    nx_u8: np.ndarray,
    ny_u8: np.ndarray,
    grad_mag_u8: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode uint8 Lasagna ``nx``/``ny`` channels into unit ``zyx`` normals and validity mask.

    Matches ``ScrollPrize/villa/spiral-fitting/losses.py`` (`_decode_uint8_normal`) and
    ``ScrollPrize/villa/lasagna/winding_phase_field.py``.
    """
    nx_u8 = np.asarray(nx_u8)
    ny_u8 = np.asarray(ny_u8)
    valid = (nx_u8 != 0) | (ny_u8 != 0)
    if grad_mag_u8 is not None:
        valid = valid & (np.asarray(grad_mag_u8) > 0)

    nx = (nx_u8.astype(np.float32) - 128.0) / 127.0
    ny = (ny_u8.astype(np.float32) - 128.0) / 127.0
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, None))
    vec_zyx = np.stack([nz, ny, nx], axis=-1)
    norm = np.linalg.norm(vec_zyx, axis=-1, keepdims=True)
    vec_zyx = np.divide(vec_zyx, np.maximum(norm, 1e-8))
    vec_zyx[~valid] = 0.0
    return vec_zyx, valid


def decode_lasagna_grad_mag(
    grad_mag_u8: np.ndarray,
    *,
    grad_mag_factor: float,
    grad_mag_encode_scale: float,
    base_per_working_voxel: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode uint8 ``grad_mag`` to winding density in **windings per working voxel**.

    Source: ``ScrollPrize/villa/lasagna/winding_phase_field.py`` (`gain = factor / encoding`
    in windings per base voxel) and ``losses.py`` (`density_decode`).
    """
    arr = np.asarray(grad_mag_u8)
    valid = arr > 0
    density_per_base = arr.astype(np.float32) * (
        float(grad_mag_factor) / float(grad_mag_encode_scale)
    )
    density_per_working = density_per_base * float(base_per_working_voxel)
    density_per_working[~valid] = 0.0
    return density_per_working, valid


def decode_lasagna_cos(cos_u8: np.ndarray) -> np.ndarray:
    """Decode uint8 ``cos`` channel (0..255) to ``[-1.0, 1.0]`` float32."""
    return (np.asarray(cos_u8, dtype=np.float32) / 127.5) - 1.0


def load_umbilicus_z_to_yx(
    source: str | Path | dict[str, Any],
    *,
    coordinate_scale: float = 1.0,
    fs: s3fs.S3FileSystem | None = None,
) -> interp1d:
    """Load an ``umbilicus.json`` (local path, S3 path, or parsed dict) -> ``z -> [y, x]``."""
    if isinstance(source, dict):
        data = source
    else:
        src_str = str(source)
        if fs is not None and (src_str.startswith("vesuvius-challenge-open-data/") or src_str.startswith("s3://")):
            s3_key = src_str[5:] if src_str.startswith("s3://") else src_str
            data = json.loads(fs.cat_file(s3_key).decode("utf-8"))
        else:
            data = json.loads(Path(src_str).read_text())

    pts = sorted(data["control_points"], key=lambda p: p["z"])
    zs = np.asarray([p["z"] for p in pts], dtype=np.float64) * float(coordinate_scale)
    yxs = np.asarray([(p["y"], p["x"]) for p in pts], dtype=np.float64) * float(coordinate_scale)
    return interp1d(zs, yxs, axis=0, fill_value="extrapolate")


@dataclass
class SlabData:
    """Decoded multi-cue slab stored at native array scales (no dense 64x upsampling)."""

    scroll: str
    z0_working: int
    z1_working: int
    y0_working: int
    y1_working: int
    x0_working: int
    x1_working: int
    working_shape_zyx: tuple[int, int, int]
    base_per_working_voxel: float
    surface_prob: np.ndarray        # float32 (Z_w, Y_w, X_w) in [0, 1]
    grad_mag_density: np.ndarray    # float32 (Z_las, Y_las, X_las) in windings / working-voxel
    grad_mag_valid: np.ndarray      # bool (Z_las, Y_las, X_las)
    normal_zyx: np.ndarray          # float32 (Z_las, Y_las, X_las, 3) unit vectors in zyx
    normal_valid: np.ndarray        # bool (Z_las, Y_las, X_las)
    cos_field: np.ndarray           # float32 (Z_cos, Y_cos, X_cos) in [-1, 1]
    z_to_umbilicus_yx: interp1d
    cos_scale: int = 1
    las_scale: int = 1
    cos_origin_coarse: tuple[int, int, int] | None = None
    las_origin_coarse: tuple[int, int, int] | None = None

    def _cos_origin(self) -> np.ndarray:
        if self.cos_origin_coarse is not None:
            return np.asarray(self.cos_origin_coarse, dtype=np.float64)
        return np.array([self.z0_working, self.y0_working, self.x0_working], dtype=np.float64)

    def _las_origin(self) -> np.ndarray:
        if self.las_origin_coarse is not None:
            return np.asarray(self.las_origin_coarse, dtype=np.float64)
        return np.array([self.z0_working, self.y0_working, self.x0_working], dtype=np.float64)

    def contains_working(self, pts_zyx: np.ndarray) -> np.ndarray:
        """Return bool mask of working-grid ``(z, y, x)`` points inside this slab's bounds."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        return (
            (pts[..., 0] >= self.z0_working) & (pts[..., 0] <= self.z1_working - 1.0)
            & (pts[..., 1] >= self.y0_working) & (pts[..., 1] <= self.y1_working - 1.0)
            & (pts[..., 2] >= self.x0_working) & (pts[..., 2] <= self.x1_working - 1.0)
        )

    def sample_surface(self, pts_zyx: np.ndarray) -> np.ndarray:
        """Trilinear sample of ``surface_prob`` at working-grid ``(N, 3)`` coordinates."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        local = pts - np.array([self.z0_working, self.y0_working, self.x0_working], dtype=np.float64)
        return ndi.map_coordinates(
            self.surface_prob, local.T, order=1, mode="nearest", prefilter=False
        )

    def sample_cos(self, pts_zyx: np.ndarray) -> np.ndarray:
        """Trilinear sample of ``cos_field`` directly on its native grid."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        f = float(self.cos_scale)
        local = (pts + 0.5) / f - 0.5 - self._cos_origin() if f != 1.0 else (pts - self._cos_origin())
        return ndi.map_coordinates(
            self.cos_field, local.T, order=1, mode="nearest", prefilter=False
        )

    def sample_grad_mag(self, pts_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sample ``(density_per_working, valid_mask)`` directly on the native ``grad_mag`` grid."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        f = float(self.las_scale)
        local = (pts + 0.5) / f - 0.5 - self._las_origin() if f != 1.0 else (pts - self._las_origin())
        sz, sy, sx = self.grad_mag_valid.shape
        iz = np.clip(np.round(local[:, 0]).astype(np.intp), 0, sz - 1)
        iy = np.clip(np.round(local[:, 1]).astype(np.intp), 0, sy - 1)
        ix = np.clip(np.round(local[:, 2]).astype(np.intp), 0, sx - 1)
        valid = self.grad_mag_valid[iz, iy, ix]
        dens = ndi.map_coordinates(
            self.grad_mag_density, local.T, order=1, mode="nearest", prefilter=False
        )
        dens = np.where(valid, dens, 0.0)
        return dens, valid

    def sample_normal(self, pts_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sample nearest-neighbor ``(normal_zyx, normal_valid)`` on the native normal grid."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        f = float(self.las_scale)
        local = (pts + 0.5) / f - 0.5 - self._las_origin() if f != 1.0 else (pts - self._las_origin())
        sz, sy, sx = self.normal_valid.shape
        iz = np.clip(np.round(local[:, 0]).astype(np.intp), 0, sz - 1)
        iy = np.clip(np.round(local[:, 1]).astype(np.intp), 0, sy - 1)
        ix = np.clip(np.round(local[:, 2]).astype(np.intp), 0, sx - 1)
        return self.normal_zyx[iz, iy, ix], self.normal_valid[iz, iy, ix]


class ScrollReader:
    """Streaming OME-Zarr reader for a scroll's surface_m7, lasagna, and umbilicus."""

    def __init__(
        self,
        scroll_name: str,
        *,
        cache_root: Path | str = "data/cache",
        local_umbilicus_path: Path | str | None = None,
        local_umbilicus_is_working_scale: bool = False,
    ) -> None:
        self.spec: ScrollSpec = get_scroll_spec(scroll_name)
        self.cache_root = Path(cache_root) / self.spec.name
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.fs = s3fs.S3FileSystem(anon=True)

        las_cache = self.cache_root / "lasagna.json"
        if las_cache.is_file():
            self.lasagna_manifest = json.loads(las_cache.read_text())
        else:
            raw = self.fs.cat_file(self.spec.lasagna_manifest_s3).decode("utf-8")
            las_cache.write_text(raw)
            self.lasagna_manifest = json.loads(raw)

        self.base_shape_zyx = tuple(int(v) for v in self.lasagna_manifest["base_shape_zyx"])
        self.grad_mag_factor = float(self.lasagna_manifest.get("grad_mag_factor", 1.0))
        self.grad_mag_encode_scale = float(self.lasagna_manifest.get("grad_mag_encode_scale", 1000.0))

        surf_store = DiskCachedS3Store(
            f"{self.spec.surface_zarr_s3}/0", self.cache_root / "surface_m7_0", self.fs
        )
        self.surface_arr = zarr.open_array(surf_store, mode="r")
        self.working_shape_zyx = tuple(int(v) for v in self.surface_arr.shape)
        self.base_per_working = round(self.base_shape_zyx[0] / self.working_shape_zyx[0])
        if self.base_per_working < 1:
            raise ValueError(
                f"Unexpected working shape {self.working_shape_zyx} vs base {self.base_shape_zyx}"
            )
        self.working_scaledown = int(round(np.log2(self.base_per_working)))

        groups = self.lasagna_manifest["groups"]
        self._las_arrays: dict[str, zarr.Array] = {}
        self._las_scaledown: dict[str, int] = {}
        for key in ("cos", "grad_mag", "nx", "ny"):
            grp = groups[key]
            zarr_rel = grp["zarr"]
            sd = int(grp["scaledown"])
            store = DiskCachedS3Store(
                f"{self.spec.lasagna_dir_s3}/{zarr_rel}",
                self.cache_root / f"lasagna_{key}_sd{sd}",
                self.fs,
            )
            self._las_arrays[key] = zarr.open_array(store, mode="r")
            self._las_scaledown[key] = sd

        if self._las_scaledown["grad_mag"] != self._las_scaledown["nx"] or self._las_scaledown["nx"] != self._las_scaledown["ny"]:
            raise ValueError("Expected grad_mag, nx, ny at identical scaledown")

        if local_umbilicus_path is not None:
            scale = 1.0 if local_umbilicus_is_working_scale else (1.0 / self.base_per_working)
            self.z_to_umbilicus_yx = load_umbilicus_z_to_yx(
                local_umbilicus_path, coordinate_scale=scale
            )
        else:
            umb_cache = self.cache_root / "umbilicus_base.json"
            if umb_cache.is_file():
                umb_data = json.loads(umb_cache.read_text())
            else:
                raw_u = self.fs.cat_file(self.spec.umbilicus_s3).decode("utf-8")
                umb_cache.write_text(raw_u)
                umb_data = json.loads(raw_u)
            self.z_to_umbilicus_yx = load_umbilicus_z_to_yx(
                umb_data, coordinate_scale=1.0 / self.base_per_working
            )

    def _read_coarse_box(
        self,
        key: str,
        z0_w: int,
        z1_w: int,
        y0_w: int,
        y1_w: int,
        x0_w: int,
        x1_w: int,
    ) -> tuple[np.ndarray, int, tuple[int, int, int]]:
        """Read a coarse lasagna array covering the working box with a 1-voxel margin."""
        arr = self._las_arrays[key]
        factor = 2 ** (self._las_scaledown[key] - self.working_scaledown)
        az, ay, ax = arr.shape
        cz0 = max(0, (z0_w // factor) - 1)
        cz1 = min(az, ((z1_w - 1) // factor) + 2)
        cy0 = max(0, (y0_w // factor) - 1)
        cy1 = min(ay, ((y1_w - 1) // factor) + 2)
        cx0 = max(0, (x0_w // factor) - 1)
        cx1 = min(ax, ((x1_w - 1) // factor) + 2)
        sub = np.asarray(arr[cz0:cz1, cy0:cy1, cx0:cx1], dtype=np.uint8)
        return sub, factor, (cz0, cy0, cx0)

    def read_slab(
        self,
        z0_w: int,
        z1_w: int,
        y0_w: int | None = None,
        y1_w: int | None = None,
        x0_w: int | None = None,
        x1_w: int | None = None,
    ) -> SlabData:
        """Read a bounded slab in working-grid coords without dense 3D upsampling."""
        Z, Y, X = self.working_shape_zyx
        z0 = max(0, int(z0_w))
        z1 = min(Z, int(z1_w))
        y0 = 0 if y0_w is None else max(0, int(y0_w))
        y1 = Y if y1_w is None else min(Y, int(y1_w))
        x0 = 0 if x0_w is None else max(0, int(x0_w))
        x1 = X if x1_w is None else min(X, int(x1_w))

        surf_u8 = np.asarray(self.surface_arr[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
        surf_prob = surf_u8.astype(np.float32) / 255.0

        gm_u8, las_scale, las_orig = self._read_coarse_box("grad_mag", z0, z1, y0, y1, x0, x1)
        nx_u8, _, _ = self._read_coarse_box("nx", z0, z1, y0, y1, x0, x1)
        ny_u8, _, _ = self._read_coarse_box("ny", z0, z1, y0, y1, x0, x1)
        cos_u8, cos_scale, cos_orig = self._read_coarse_box("cos", z0, z1, y0, y1, x0, x1)

        gm_density, gm_valid = decode_lasagna_grad_mag(
            gm_u8,
            grad_mag_factor=self.grad_mag_factor,
            grad_mag_encode_scale=self.grad_mag_encode_scale,
            base_per_working_voxel=float(self.base_per_working),
        )
        normal_zyx, normal_valid = decode_lasagna_normal_zyx(nx_u8, ny_u8, grad_mag_u8=gm_u8)
        cos_field = decode_lasagna_cos(cos_u8)

        return SlabData(
            scroll=self.spec.name,
            z0_working=z0,
            z1_working=z1,
            y0_working=y0,
            y1_working=y1,
            x0_working=x0,
            x1_working=x1,
            working_shape_zyx=self.working_shape_zyx,
            base_per_working_voxel=float(self.base_per_working),
            surface_prob=surf_prob,
            grad_mag_density=gm_density,
            grad_mag_valid=gm_valid,
            normal_zyx=normal_zyx,
            normal_valid=normal_valid,
            cos_field=cos_field,
            z_to_umbilicus_yx=self.z_to_umbilicus_yx,
            cos_scale=cos_scale,
            las_scale=las_scale,
            cos_origin_coarse=cos_orig,
            las_origin_coarse=las_orig,
        )
