"""
src/contour_detection.py
========================
PHASE 2 — "Topological analysis": stop looking at pixels, start looking
at geometry.

Step 1  Trace the boundary
        cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        RETR_EXTERNAL forces the algorithm to capture only the outermost
        boundary, ignoring internal features like the gear's centre hole.

Step 2  The rubber-band concept
        hull = cv2.convexHull(contour, returnPoints=False)
        returnPoints=False is STRICTLY REQUIRED so the hull is expressed as
        contour indices — the format cv2.convexityDefects consumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

import config


@dataclass
class DetectedObject:
    """One physical part found on the conveyor belt."""

    contour: np.ndarray                       # (N, 1, 2) int32 boundary points
    area: float                               # px^2
    bounding_box: tuple[int, int, int, int]   # x, y, w, h
    hull_indices: np.ndarray                  # cv2.convexHull(..., returnPoints=False)
    hull_points: np.ndarray = field(repr=False, default=None)  # for drawing

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.bounding_box
        return (x + w // 2, y + h // 2)


class ContourAnalyzer:
    """Finds inspectable objects in a clean binary mask."""

    def __init__(
        self,
        min_area_ratio: float = config.MIN_CONTOUR_AREA_RATIO,
        min_area_px: float = config.MIN_CONTOUR_AREA_PX,
    ) -> None:
        self._min_area_ratio = min_area_ratio
        self._min_area_px = min_area_px

    # ------------------------------------------------------------------ #
    def find_objects(self, binary_mask: np.ndarray) -> list[DetectedObject]:
        """
        Extract every significant external contour from *binary_mask*.

        Parameters
        ----------
        binary_mask:
            Single-channel uint8 image where the parts are white (255).

        Returns
        -------
        list[DetectedObject]
            Largest-first list of objects worth inspecting. Empty if the
            belt is empty.
        """
        if binary_mask is None or binary_mask.size == 0:
            return []

        contours, _hierarchy = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        frame_area = float(binary_mask.shape[0] * binary_mask.shape[1])
        min_area = max(self._min_area_px, frame_area * self._min_area_ratio)

        objects: list[DetectedObject] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue  # dust / reflections

            hull_indices = self._safe_hull_indices(contour)
            if hull_indices is None:
                continue

            hull_points = cv2.convexHull(contour, returnPoints=True)
            objects.append(
                DetectedObject(
                    contour=contour,
                    area=float(area),
                    bounding_box=cv2.boundingRect(contour),
                    hull_indices=hull_indices,
                    hull_points=hull_points,
                )
            )

        objects.sort(key=lambda obj: obj.area, reverse=True)
        return objects

    # ------------------------------------------------------------------ #
    @staticmethod
    def _safe_hull_indices(contour: np.ndarray) -> Optional[np.ndarray]:
        """
        Compute hull indices, guarding against the well-known OpenCV
        "convex hull indices are not monotonous" assertion that can occur
        on degenerate contours. Returns ``None`` if the contour cannot
        yield a usable hull.
        """
        if len(contour) < 4:
            return None
        try:
            hull = cv2.convexHull(contour, returnPoints=False)
        except cv2.error:
            return None
        if hull is None or len(hull) < 3:
            return None
        return hull
