"""
src/defect_detection.py
=======================
PHASE 3 — "The Tolerance Gate".

Step 3 of the topology chain plus the decision logic:

    defects = cv2.convexityDefects(contour, hull_indices)

Each row of the returned array is the 4-element vector described in the
project brief::

    [start_index, end_index, farthest_point_index, distance]

CRITICAL TRAP (per project brief): OpenCV returns ``distance`` as a
fixed-point integer scaled by 256. The actual pixel depth is::

    actual_distance = d_raw / 256.0

Decision logic
--------------
A healthy gear produces one convexity defect per tooth valley, and — because
teeth are manufactured identically — every valley has an almost identical
depth and chord span. A broken or missing tooth collapses the local geometry
inward, producing a valley whose *depth* and/or *span* is a clear statistical
outlier versus the median of the same gear ("adaptive dual-criterion gate").
This makes the gate invariant to gear size, camera distance and rotation.

A classic absolute gate (``actual_distance > THRESHOLD_MAX``) is also
provided and can be selected in :mod:`config` to match the slide deck 1:1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import cv2
import numpy as np

import config
from src.contour_detection import DetectedObject


class Verdict(str, Enum):
    """Final quality verdict for one object."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"  # object is not analysable as a gear (e.g. a bolt)


@dataclass(frozen=True)
class ConvexityGap:
    """One convexity defect (tooth valley) in actual-pixel units."""

    start_point: tuple[int, int]
    end_point: tuple[int, int]
    farthest_point: tuple[int, int]
    depth_px: float          # d_raw / 256.0  (the "critical trap" fix)
    span_px: float           # chord length |start - end|
    is_anomaly: bool = False
    trigger: str = ""        # "depth", "span", "depth+span" or "" for normal


@dataclass
class GearReport:
    """Full inspection report for one detected object."""

    verdict: Verdict
    gaps: list[ConvexityGap] = field(default_factory=list)
    anomalies: list[ConvexityGap] = field(default_factory=list)
    tooth_gap_count: int = 0
    median_depth_px: float = 0.0
    median_span_px: float = 0.0
    depth_limit_px: float = 0.0     # the effective calibrated THRESHOLD_MAX
    span_limit_px: float = 0.0
    confidence: float = 0.0         # 0..1 confidence in the verdict
    reason: str = ""


class GearDefectDetector:
    """
    Analyses a single :class:`DetectedObject` and issues a PASS/FAIL verdict.
    """

    def __init__(
        self,
        min_gap_depth_px: float = config.MIN_GAP_DEPTH_PX,
        depth_ratio: float = config.DEFECT_DEPTH_RATIO,
        span_ratio: float = config.DEFECT_SPAN_RATIO,
        adaptive: bool = config.ADAPTIVE_GATE,
        absolute_threshold_px: float = config.THRESHOLD_MAX_PX,
        min_tooth_gaps: int = config.MIN_TOOTH_GAPS,
    ) -> None:
        self._min_gap_depth = min_gap_depth_px
        self._depth_ratio = depth_ratio
        self._span_ratio = span_ratio
        self._adaptive = adaptive
        self._absolute_threshold = absolute_threshold_px
        self._min_tooth_gaps = min_tooth_gaps

    # ------------------------------------------------------------------ #
    def analyze(self, obj: DetectedObject) -> GearReport:
        """
        Run Step 3 (convexity-defect measurement) + the tolerance gate.

        Never raises: any OpenCV failure downgrades the verdict to UNKNOWN
        so a single odd frame cannot crash the production loop.
        """
        raw_defects = self._safe_convexity_defects(obj)
        if raw_defects is None:
            return GearReport(
                verdict=Verdict.UNKNOWN,
                reason="Convexity defects could not be computed for this contour.",
            )

        gaps = self._decode_gaps(obj.contour, raw_defects)
        if len(gaps) < self._min_tooth_gaps:
            return GearReport(
                verdict=Verdict.UNKNOWN,
                gaps=gaps,
                tooth_gap_count=len(gaps),
                reason=(
                    f"Only {len(gaps)} tooth valleys found "
                    f"(min {self._min_tooth_gaps}); object is not a gear."
                ),
            )

        return self._tolerance_gate(gaps)

    # ------------------------------------------------------------------ #
    # Step 3a — measurement
    # ------------------------------------------------------------------ #
    @staticmethod
    def _safe_convexity_defects(obj: DetectedObject) -> Optional[np.ndarray]:
        """
        Call ``cv2.convexityDefects`` defensively.

        Some OpenCV builds assert "convex hull indices are not monotonous"
        on rare contours; sorting the indices is the documented workaround.
        """
        try:
            return cv2.convexityDefects(obj.contour, obj.hull_indices)
        except cv2.error:
            try:
                sorted_hull = np.sort(obj.hull_indices.flatten())[::-1].reshape(-1, 1)
                return cv2.convexityDefects(obj.contour, sorted_hull)
            except cv2.error:
                return None

    def _decode_gaps(
        self, contour: np.ndarray, raw_defects: np.ndarray
    ) -> list[ConvexityGap]:
        """
        Decode the raw Nx1x4 defect array into pixel-unit :class:`ConvexityGap`
        objects, discarding sub-noise gaps.
        """
        gaps: list[ConvexityGap] = []
        if raw_defects is None:
            return gaps

        for row in raw_defects[:, 0, :]:
            start_idx, end_idx, far_idx, d_raw = (int(v) for v in row)

            # >>> THE CRITICAL TRAP FIX <<<
            depth_px = float(d_raw) / config.CONVEXITY_FIXED_POINT_SCALE

            if depth_px < self._min_gap_depth:
                continue  # sensor noise, not a tooth valley

            start = tuple(int(v) for v in contour[start_idx][0])
            end = tuple(int(v) for v in contour[end_idx][0])
            far = tuple(int(v) for v in contour[far_idx][0])
            span_px = float(np.hypot(end[0] - start[0], end[1] - start[1]))

            gaps.append(
                ConvexityGap(
                    start_point=start,
                    end_point=end,
                    farthest_point=far,
                    depth_px=depth_px,
                    span_px=span_px,
                )
            )
        return gaps

    # ------------------------------------------------------------------ #
    # Step 3b — the tolerance gate
    # ------------------------------------------------------------------ #
    def _tolerance_gate(self, gaps: list[ConvexityGap]) -> GearReport:
        """Compare every valley against the calibrated limits and decide."""
        depths = np.array([g.depth_px for g in gaps], dtype=np.float64)
        spans = np.array([g.span_px for g in gaps], dtype=np.float64)

        median_depth = float(np.median(depths))
        median_span = float(np.median(spans))

        if self._adaptive:
            depth_limit = median_depth * self._depth_ratio
            span_limit = median_span * self._span_ratio
        else:
            depth_limit = self._absolute_threshold
            span_limit = float("inf")  # classic mode gates on depth only

        anomalies: list[ConvexityGap] = []
        flagged: list[ConvexityGap] = []
        worst_ratio = 0.0

        for gap in gaps:
            depth_hit = gap.depth_px > depth_limit
            span_hit = gap.span_px > span_limit
            trigger = "+".join(
                name for name, hit in (("depth", depth_hit), ("span", span_hit)) if hit
            )
            annotated = ConvexityGap(
                start_point=gap.start_point,
                end_point=gap.end_point,
                farthest_point=gap.farthest_point,
                depth_px=gap.depth_px,
                span_px=gap.span_px,
                is_anomaly=bool(trigger),
                trigger=trigger,
            )
            flagged.append(annotated)
            if annotated.is_anomaly:
                anomalies.append(annotated)

            # Track the worst excess ratio for the confidence score.
            ratios = [gap.depth_px / depth_limit if depth_limit > 0 else 0.0]
            if np.isfinite(span_limit) and span_limit > 0:
                ratios.append(gap.span_px / span_limit)
            worst_ratio = max(worst_ratio, max(ratios))

        verdict = Verdict.FAIL if anomalies else Verdict.PASS
        confidence = self._confidence(worst_ratio, failed=bool(anomalies))

        if anomalies:
            worst = max(
                anomalies,
                key=lambda g: max(
                    g.depth_px / depth_limit if depth_limit > 0 else 0.0,
                    g.span_px / span_limit if np.isfinite(span_limit) and span_limit > 0 else 0.0,
                ),
            )
            if "depth" in worst.trigger:
                detail = (
                    f"valley depth {worst.depth_px:.1f}px exceeds limit "
                    f"{depth_limit:.1f}px (median {median_depth:.1f}px)"
                )
            else:
                detail = (
                    f"valley span {worst.span_px:.1f}px exceeds limit "
                    f"{span_limit:.1f}px (median {median_span:.1f}px)"
                )
            reason = f"{len(anomalies)} structural defect(s): worst {detail}."
        else:
            reason = (
                f"All {len(gaps)} tooth valleys within tolerance "
                f"(median depth {median_depth:.1f}px, limit {depth_limit:.1f}px)."
            )

        return GearReport(
            verdict=verdict,
            gaps=flagged,
            anomalies=anomalies,
            tooth_gap_count=len(gaps),
            median_depth_px=median_depth,
            median_span_px=median_span,
            depth_limit_px=depth_limit,
            span_limit_px=span_limit,
            confidence=confidence,
            reason=reason,
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _confidence(worst_ratio: float, failed: bool) -> float:
        """
        Map the worst limit-excess ratio to a 0..1 confidence.

        * FAIL: the further the worst valley exceeds the limit, the more
          confident the rejection (ratio 1.0 -> 0.55, ratio >= 2.0 -> 0.99).
        * PASS: the further BELOW the limit every valley sits, the more
          confident the acceptance.
        """
        if failed:
            margin = min(max(worst_ratio - 1.0, 0.0), 1.0)
            return round(min(0.55 + 0.44 * margin, 0.99), 2)
        margin = min(max(1.0 - worst_ratio, 0.0), 1.0)
        return round(min(0.55 + 0.44 * margin, 0.99), 2)
