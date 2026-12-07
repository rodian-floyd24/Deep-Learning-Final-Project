"""Shared preprocessing for Sen1Floods11 radar and water labels."""
from __future__ import annotations

import numpy as np

BLOCK_SIZE = 4
MIN_VALID_PIXELS = 8


def block_sum(array: np.ndarray, block_size: int = BLOCK_SIZE) -> np.ndarray:
    height, width = array.shape[-2:]
    if height % block_size or width % block_size:
        raise ValueError(f"Height and width must be multiples of {block_size}.")
    shape = (*array.shape[:-2], height // block_size, block_size, width // block_size, block_size)
    return array.reshape(shape).sum(axis=(-1, -3))


def pool_radar(radar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average VV/VH dB in nonoverlapping 4 × 4 blocks with shared radar support.

    Supply masked Rasterio cells as NaNs. Output cells with fewer than eight
    co-observed native pixels have NaN in both returned bands.
    """
    radar = np.asarray(radar, dtype=np.float32)
    if radar.ndim != 3 or radar.shape[0] != 2:
        raise ValueError("Radar must have shape (2, height, width) in VV/VH order.")
    native_support = np.isfinite(radar).all(axis=0)
    support_count = block_sum(native_support)
    pooled_sum = block_sum(np.where(native_support, radar, 0.0))
    result = np.full(pooled_sum.shape, np.nan, dtype=np.float32)
    np.divide(pooled_sum, support_count, where=support_count >= MIN_VALID_PIXELS, out=result)
    return result, native_support


def pool_water(labels: np.ndarray, native_support: np.ndarray) -> np.ndarray:
    """Strict majority of co-observed water/land labels, with ties ignored."""
    if labels.shape != native_support.shape:
        raise ValueError("Label and radar arrays must have the same native spatial shape.")
    if not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("Expected publisher label codes -1 (ignore), 0 (not water), 1 (water).")
    water = block_sum((labels == 1) & native_support)
    land = block_sum((labels == 0) & native_support)
    enough_support = water + land >= MIN_VALID_PIXELS
    result = np.full(water.shape, -1, dtype=np.int8)
    result[enough_support & (water > land)] = 1
    result[enough_support & (land > water)] = 0
    return result
