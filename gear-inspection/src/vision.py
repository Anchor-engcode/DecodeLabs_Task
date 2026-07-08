"""
src/vision.py
=============
The vision system orchestrator: wires Phase 1 (preprocessing), Phase 2
(topology) and Phase 3 (tolerance gate) into a single ``inspect_frame``
call, renders live annotations, builds the 4-tile diagnostic dashboard and
implements the PLC-style triple-verification latch from the project brief.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

import config
from src.contour_detection import ContourAnalyzer, DetectedObject
from src.defect_detection import GearDefectDetector, GearReport, Verdict
from src.preprocessing import PreprocessResult, Preprocessor
from src.utils import Stopwatch, get_logger


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class FrameResult:
    """Everything the pipeline knows about one frame."""

    frame: np.ndarray                       # (possibly resized) input frame
    pre: PreprocessResult
    objects: list[DetectedObject] = field(default_factory=list)
    reports: list[GearReport] = field(default_factory=list)
    verdict: Verdict = Verdict.UNKNOWN      # frame-level verdict
    total_defects: int = 0
    processing_ms: float = 0.0
    annotated: np.ndarray | None = None
    dashboard: np.ndarray | None = None

    @property
    def object_count(self) -> int:
        return len(self.objects)


class StabilityFilter:
    """
    Triple-verification latch (per project brief: "Why route to a PLC?").

    In live/video mode a FAIL is only *latched* after
    ``config.CONSECUTIVE_FAIL_FRAMES`` consecutive FAIL frames, which
    industrial testing shows reduces false rejection rates dramatically
    compared to standalone single-frame camera logic.
    """

    def __init__(self, required: int = config.CONSECUTIVE_FAIL_FRAMES) -> None:
        self._required = max(1, required)
        self._streak = 0

    def update(self, raw_verdict: Verdict) -> Verdict:
        """Feed the instantaneous verdict; return the latched verdict."""
        if raw_verdict is Verdict.FAIL:
            self._streak += 1
        else:
            self._streak = 0
        if raw_verdict is Verdict.FAIL and self._streak < self._required:
            return Verdict.PASS  # not yet confirmed -> do not trip the gate
        return raw_verdict

    def reset(self) -> None:
        self._streak = 0


# --------------------------------------------------------------------------- #
# The vision system
# --------------------------------------------------------------------------- #
class VisionSystem:
    """
    End-to-end Input -> Process -> Output inspection engine.

    Usage::

        system = VisionSystem()
        result = system.inspect_frame(frame_bgr)
        cv2.imshow("out", result.dashboard)
    """

    def __init__(self) -> None:
        self._log = get_logger()
        self._preprocessor = Preprocessor()
        self._contours = ContourAnalyzer()
        self._detector = GearDefectDetector()

    # ------------------------------------------------------------------ #
    def inspect_frame(
        self, frame_bgr: np.ndarray, fps: float | None = None
    ) -> FrameResult:
        """
        Run the complete IPO pipeline on one BGR frame.

        Parameters
        ----------
        frame_bgr:
            Raw input frame.
        fps:
            Smoothed FPS to print on the HUD (live mode); ``None`` hides it.
        """
        with Stopwatch() as watch:
            pre = self._preprocessor.run(frame_bgr)
            objects = self._contours.find_objects(pre.cleaned)
            reports = [self._detector.analyze(obj) for obj in objects]

        result = FrameResult(
            frame=frame_bgr,
            pre=pre,
            objects=objects,
            reports=reports,
            verdict=self._frame_verdict(reports),
            total_defects=sum(len(r.anomalies) for r in reports),
            processing_ms=watch.elapsed_ms,
        )
        result.annotated = self._render_annotations(result, fps)
        if config.DASHBOARD_ENABLED:
            result.dashboard = self._render_dashboard(result)
        return result

    # ------------------------------------------------------------------ #
    @staticmethod
    def _frame_verdict(reports: list[GearReport]) -> Verdict:
        """One bad part fails the whole frame; no parts -> UNKNOWN."""
        if not reports:
            return Verdict.UNKNOWN
        if any(r.verdict is Verdict.FAIL for r in reports):
            return Verdict.FAIL
        if all(r.verdict is Verdict.UNKNOWN for r in reports):
            return Verdict.UNKNOWN
        return Verdict.PASS

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def _render_annotations(
        self, result: FrameResult, fps: float | None
    ) -> np.ndarray:
        """Draw contours, hulls, defect boxes and the HUD onto a copy."""
        canvas = (
            result.frame.copy()
            if result.frame.ndim == 3
            else cv2.cvtColor(result.frame, cv2.COLOR_GRAY2BGR)
        )

        for obj, report in zip(result.objects, result.reports):
            self._draw_object(canvas, obj, report)

        self._draw_hud(canvas, result, fps)
        return canvas

    def _draw_object(
        self, canvas: np.ndarray, obj: DetectedObject, report: GearReport
    ) -> None:
        verdict_color = {
            Verdict.PASS: config.COLOR_PASS,
            Verdict.FAIL: config.COLOR_FAIL,
            Verdict.UNKNOWN: config.COLOR_INFO,
        }[report.verdict]

        # Outer boundary + rubber-band hull.
        cv2.drawContours(canvas, [obj.contour], -1, config.COLOR_CONTOUR, 2)
        if obj.hull_points is not None:
            cv2.drawContours(canvas, [obj.hull_points], -1, config.COLOR_HULL, 1)

        # Object-level bounding box + label.
        x, y, w, h = obj.bounding_box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), verdict_color, config.BOX_THICKNESS)
        label = (
            f"{report.verdict.value}"
            f" | valleys:{report.tooth_gap_count}"
            f" | conf:{report.confidence:.2f}"
        )
        self._put_label(canvas, label, (x, max(22, y - 8)), verdict_color)

        # Red boxes around every anomalous valley — coordinates dynamically
        # derived from the farthest_point of the defect array (per spec).
        for idx, gap in enumerate(report.anomalies, start=1):
            fx, fy = gap.farthest_point
            side = max(
                config.DEFECT_BOX_MIN_SIZE,
                int(gap.depth_px * config.DEFECT_BOX_DEPTH_FACTOR),
            )
            top_left = (fx - side // 2, fy - side // 2)
            bottom_right = (fx + side // 2, fy + side // 2)
            cv2.rectangle(canvas, top_left, bottom_right, (0, 0, 255), 2)
            cv2.circle(canvas, (fx, fy), 4, (0, 0, 255), -1)
            self._put_label(
                canvas,
                f"DEFECT #{idx} d={gap.depth_px:.0f}px",
                (top_left[0], max(16, top_left[1] - 6)),
                (0, 0, 255),
            )

    def _draw_hud(
        self, canvas: np.ndarray, result: FrameResult, fps: float | None
    ) -> None:
        """Top status banner: verdict, counts, timing, FPS."""
        verdict_color = {
            Verdict.PASS: config.COLOR_PASS,
            Verdict.FAIL: config.COLOR_FAIL,
            Verdict.UNKNOWN: config.COLOR_INFO,
        }[result.verdict]

        banner_h = 58
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (canvas.shape[1], banner_h), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, dst=canvas)

        headline = {
            Verdict.PASS: "PASS: PART WITHIN TOLERANCE",
            Verdict.FAIL: "FAIL: STRUCTURAL DEFECT DETECTED",
            Verdict.UNKNOWN: "STANDBY: NO INSPECTABLE PART",
        }[result.verdict]
        cv2.putText(
            canvas, headline, (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, verdict_color, 2, cv2.LINE_AA,
        )

        stats = (
            f"objects:{result.object_count}  defects:{result.total_defects}"
            f"  proc:{result.processing_ms:.1f}ms"
        )
        if fps is not None:
            stats += f"  fps:{fps:.1f}"
        cv2.putText(
            canvas, stats, (12, 47),
            cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, config.COLOR_TEXT, 1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _put_label(
        canvas: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int]
    ) -> None:
        """Text with a dark backing plate for readability on any background."""
        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, 1
        )
        x, y = org
        cv2.rectangle(
            canvas, (x - 2, y - th - 4), (x + tw + 2, y + baseline), (25, 25, 25), -1
        )
        cv2.putText(
            canvas, text, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, color, 1, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------ #
    def _render_dashboard(self, result: FrameResult) -> np.ndarray:
        """
        2x2 diagnostic mosaic:

            [ RAW INPUT      ] [ THRESHOLD MASK ]
            [ TOPOLOGY VIEW  ] [ FINAL VERDICT  ]
        """
        tile_w = config.DASHBOARD_TILE_WIDTH
        raw = self._tile(result.frame, tile_w, "1. RAW INPUT")
        mask = self._tile(
            cv2.cvtColor(result.pre.cleaned, cv2.COLOR_GRAY2BGR),
            tile_w,
            f"2. THRESHOLD (t={result.pre.threshold_used:.0f})",
        )

        topo = cv2.cvtColor(result.pre.gray, cv2.COLOR_GRAY2BGR)
        topo = (topo * 0.35).astype(np.uint8)  # dim so overlays pop
        for obj in result.objects:
            cv2.drawContours(topo, [obj.contour], -1, config.COLOR_CONTOUR, 2)
            if obj.hull_points is not None:
                cv2.drawContours(topo, [obj.hull_points], -1, config.COLOR_HULL, 2)
        for report in result.reports:
            for gap in report.gaps:
                dot = (0, 0, 255) if gap.is_anomaly else (120, 255, 120)
                cv2.circle(topo, gap.farthest_point, 3, dot, -1)
        topo = self._tile(topo, tile_w, "3. TOPOLOGY (contour+hull+valleys)")

        verdict = self._tile(result.annotated, tile_w, "4. TOLERANCE GATE VERDICT")

        top = np.hstack([raw, mask])
        bottom = np.hstack([topo, verdict])
        return np.vstack([top, bottom])

    @staticmethod
    def _tile(image: np.ndarray, width: int, title: str) -> np.ndarray:
        """Resize to tile width, add a title strip and a thin border."""
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        scale = width / image.shape[1]
        tile = cv2.resize(
            image, (width, int(round(image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        strip = np.full((26, tile.shape[1], 3), 30, dtype=np.uint8)
        cv2.putText(
            strip, title, (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 230, 255), 1, cv2.LINE_AA,
        )
        tile = np.vstack([strip, tile])
        return cv2.copyMakeBorder(tile, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(70, 70, 70))
