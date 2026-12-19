"""Deterministic spatial train/validation regions for raster scenes."""

from dataclasses import dataclass
from math import floor


@dataclass(frozen=True)
class PatchRegion:
    """A half-open rectangular patch domain within a raster scene."""

    row_start: int
    row_end: int
    col_start: int
    col_end: int
    role: str

    def __post_init__(self) -> None:
        if self.row_start < 0 or self.col_start < 0:
            raise ValueError("region starts must be nonnegative")
        if self.row_end <= self.row_start or self.col_end <= self.col_start:
            raise ValueError("region must be a nonempty half-open rectangle")

    @property
    def shape(self) -> tuple[int, int]:
        return self.row_end - self.row_start, self.col_end - self.col_start


def split_row_regions(
    shape: tuple[int, int],
    train_fraction: float,
    guard_pixels: int,
    patch_size: int,
) -> tuple[PatchRegion, PatchRegion]:
    """Split a scene along rows, excluding a centered guard band."""
    try:
        height, width = shape
    except (TypeError, ValueError) as error:
        raise ValueError("shape must contain exactly two dimensions") from error

    if height <= 0 or width <= 0:
        raise ValueError("shape dimensions must be positive")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be strictly between zero and one")
    if guard_pixels < 0 or guard_pixels % 2:
        raise ValueError("guard_pixels must be nonnegative and even")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    boundary = floor(train_fraction * height)
    half_guard = guard_pixels // 2
    train = PatchRegion(0, boundary - half_guard, 0, width, "train")
    validation = PatchRegion(
        boundary + half_guard, height, 0, width, "validation"
    )
    if min(*train.shape, *validation.shape) < patch_size:
        raise ValueError("each region must contain a patch_size x patch_size patch")

    assert_regions_separated(train, validation, guard_pixels)
    return train, validation


def assert_regions_separated(
    train: PatchRegion,
    validation: PatchRegion,
    guard_pixels: int,
) -> None:
    """Raise when regions have different columns or insufficient row separation."""
    if guard_pixels < 0 or guard_pixels % 2:
        raise ValueError("guard_pixels must be nonnegative and even")
    if (train.col_start, train.col_end) != (validation.col_start, validation.col_end):
        raise ValueError("train and validation column domains must match")

    if train.row_end <= validation.row_start:
        separation = validation.row_start - train.row_end
    elif validation.row_end <= train.row_start:
        separation = train.row_start - validation.row_end
    else:
        separation = 0
    if separation < guard_pixels:
        raise ValueError("train and validation row separation is insufficient")
