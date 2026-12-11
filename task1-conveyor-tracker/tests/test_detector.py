"""Regression tests for the classical detector's touching-parcel splitter."""

from __future__ import annotations

import time

import cv2
import numpy as np

from conveyor_vision.config import DetectorConfig
from conveyor_vision.detector import AdaptiveForegroundDetector


def _two_touching_squares(side: int) -> np.ndarray:
    """Binary mask of two equal squares joined by a narrow neck."""
    mask = np.zeros((side + 40, 2 * side + 80), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (20 + side, 20 + side), 255, -1)
    cv2.rectangle(mask, (60 + side, 20), (60 + 2 * side, 20 + side), 255, -1)
    neck_half = max(4, side // 10)
    cy = 20 + side // 2
    cv2.rectangle(mask, (20 + side, cy - neck_half), (60 + side, cy + neck_half), 255, -1)
    return mask


def _split(side: int):
    det = AdaptiveForegroundDetector(DetectorConfig(min_area_px=100, max_area_px=10_000_000))
    mask = _two_touching_squares(side)
    crop = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    return det._split_touching_component(mask, crop, (0, 0))


def test_small_touching_parcels_are_split() -> None:
    assert len(_split(60)) == 2


def test_large_touching_parcels_are_split_quickly() -> None:
    # Blobs this size occur in 720p real footage. Before the downscaled
    # peak search this took ~2 s per blob; now it takes ~50 ms.
    start = time.perf_counter()
    boxes = _split(600)
    elapsed = time.perf_counter() - start
    assert len(boxes) == 2
    assert elapsed < 0.5
