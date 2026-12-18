"""Registry of public Vesuvius Challenge scrolls and S3 OME-Zarr URIs."""

from __future__ import annotations

from dataclasses import dataclass


S3_BUCKET = "vesuvius-challenge-open-data"


@dataclass(frozen=True)
class ScrollSpec:
    """Public S3 prediction and umbilicus paths for one scroll."""

    name: str
    voxel_size_base_um: float
    voxel_size_working_um: float
    surface_zarr_s3: str
    lasagna_dir_s3: str
    lasagna_manifest_s3: str
    umbilicus_s3: str
    spiral_outward_sense: str = "CW"


SCROLLS: dict[str, ScrollSpec] = {
    "PHercParis4": ScrollSpec(
        name="PHercParis4",
        voxel_size_base_um=2.4,
        voxel_size_working_um=9.6,
        surface_zarr_s3=(
            f"{S3_BUCKET}/PHercParis4/representations/predictions/surfaces/"
            "20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr"
        ),
        lasagna_dir_s3=(
            f"{S3_BUCKET}/PHercParis4/representations/predictions/lasagna/"
            "20260411134726-lasagna-20260419180421-L2"
        ),
        lasagna_manifest_s3=(
            f"{S3_BUCKET}/PHercParis4/representations/predictions/lasagna/"
            "20260411134726-lasagna-20260419180421-L2/"
            "PHercParis4-20260411134726-las-sd2-5b17ff6c.lasagna.json"
        ),
        umbilicus_s3=(
            f"{S3_BUCKET}/PHercParis4/representations/umbilicus/"
            "20260411134726-umbilicus-20260524235033.json"
        ),
        spiral_outward_sense="CW",
    ),
    "PHerc0125": ScrollSpec(
        name="PHerc0125",
        voxel_size_base_um=9.362,
        voxel_size_working_um=9.362,
        surface_zarr_s3=(
            f"{S3_BUCKET}/PHerc0125/representations/predictions/surfaces/"
            "20250821151825-surface-20260413222639-surface-m7-L0-th0.2.zarr"
        ),
        lasagna_dir_s3=(
            f"{S3_BUCKET}/PHerc0125/representations/predictions/lasagna/"
            "20250821151825-lasagna-20260419180421"
        ),
        lasagna_manifest_s3=(
            f"{S3_BUCKET}/PHerc0125/representations/predictions/lasagna/"
            "20250821151825-lasagna-20260419180421/"
            "PHerc0125.lasagna.json"
        ),
        umbilicus_s3=(
            f"{S3_BUCKET}/PHerc0125/representations/umbilicus/"
            "20250821151825-umbilicus-20260808111524.json"
        ),
        spiral_outward_sense="CW",
    ),
    "PHerc0332": ScrollSpec(
        name="PHerc0332",
        voxel_size_base_um=2.399,
        voxel_size_working_um=9.596,
        surface_zarr_s3=(
            f"{S3_BUCKET}/PHerc0332/representations/predictions/surfaces/"
            "20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr"
        ),
        lasagna_dir_s3=(
            f"{S3_BUCKET}/PHerc0332/representations/predictions/lasagna/"
            "20251211183505-lasagna-20260419180421-L2"
        ),
        lasagna_manifest_s3=(
            f"{S3_BUCKET}/PHerc0332/representations/predictions/lasagna/"
            "20251211183505-lasagna-20260419180421-L2/"
            "PHerc0332-20251211183505-lasagna-20260724.lasagna.json"
        ),
        umbilicus_s3=(
            f"{S3_BUCKET}/PHerc0332/representations/umbilicus/"
            "20251211183505-umbilicus-20260828110920.json"
        ),
        spiral_outward_sense="CW",
    ),
    "PHerc0800": ScrollSpec(
        name="PHerc0800",
        voxel_size_base_um=8.640,
        voxel_size_working_um=8.640,
        surface_zarr_s3=(
            f"{S3_BUCKET}/PHerc0800/representations/predictions/surfaces/"
            "20250521135224-surface-20260413222639-surface-m7-L0-th0.2.zarr"
        ),
        lasagna_dir_s3=(
            f"{S3_BUCKET}/PHerc0800/representations/predictions/lasagna/"
            "20250521135224-lasagna-20260419180421"
        ),
        lasagna_manifest_s3=(
            f"{S3_BUCKET}/PHerc0800/representations/predictions/lasagna/"
            "20250521135224-lasagna-20260419180421/"
            "PHerc0800.lasagna.json"
        ),
        umbilicus_s3=(
            f"{S3_BUCKET}/PHerc0800/representations/umbilicus/"
            "20250521135224-umbilicus-20260924033751.json"
        ),
        spiral_outward_sense="CW",
    ),
}


def get_scroll_spec(name: str) -> ScrollSpec:
    """Return the ScrollSpec for ``name`` (case-insensitive fallback)."""
    if name in SCROLLS:
        return SCROLLS[name]
    lower = name.lower()
    for key, spec in SCROLLS.items():
        if key.lower() == lower:
            return spec
    raise KeyError(f"Unknown scroll {name!r}; available: {sorted(SCROLLS)}")
