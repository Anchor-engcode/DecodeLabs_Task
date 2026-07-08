"""
main.py
=======
DecodeLabs Project 2 — Automated Quality Inspection (Computer Vision).

Entry point. Run it with zero arguments and it Just Works:

    python main.py

    * If a webcam is connected  -> live inspection of the camera feed.
    * Otherwise                 -> automatic fallback to the bundled
                                   20-image validation dataset (slideshow).

Explicit modes:

    python main.py --source webcam
    python main.py --source images --input data/samples
    python main.py --source video  --input data/samples/conveyor_simulation.avi
    python main.py --batch                       # headless dataset audit
    python main.py --no-display --save           # server / CI friendly

Keyboard controls (any display mode):
    Q / ESC   quit
    SPACE     pause / resume
    N / P     next / previous image      (image mode)
    S         save screenshot            -> output/screenshots
    A         save annotated frame       -> output/images
    R         start / stop AVI recording -> output/video
    D         toggle 4-tile dashboard vs annotated-only view
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config
from src.defect_detection import Verdict
from src.utils import (
    FPSCounter,
    create_video_writer,
    get_logger,
    gui_available,
    list_dataset_images,
    open_camera,
    resize_to_width,
    save_image,
    timestamp,
)
from src.vision import FrameResult, StabilityFilter, VisionSystem

WINDOW_NAME = "DecodeLabs | Automated Quality Inspection"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Automated optical gear inspection (DecodeLabs Project 2).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        choices=["auto", "webcam", "images", "video"],
        default="auto",
        help="Input source. 'auto' probes the webcam then falls back to the dataset.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Image folder (images mode) or video file (video mode).",
    )
    parser.add_argument(
        "--camera-index", type=int, default=config.CAMERA_INDEX,
        help="Webcam index to open.",
    )
    parser.add_argument(
        "--batch", action="store_true",
        help="Headless batch audit of an image folder: processes every image, "
             "writes annotated outputs + CSV/JSON report, prints accuracy.",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Never open GUI windows (useful on servers / CI).",
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save every annotated frame/image to output/images.",
    )
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
# Display handling (graceful headless degradation)
# --------------------------------------------------------------------------- #
class Display:
    """
    Thin wrapper around cv2.imshow that degrades to headless mode if the
    OpenCV build has no GUI support (e.g. opencv-python-headless) or no
    desktop session exists. This guarantees `python main.py` never crashes.
    """

    def __init__(self, enabled: bool) -> None:
        self._log = get_logger()
        if enabled and not gui_available():
            self._log.warning(
                "No GUI available (headless build or no desktop session) — "
                "running without windows. Use --save to keep annotated frames."
            )
            enabled = False
        self.enabled = enabled
        self._window_created = False

    def show(self, image: np.ndarray) -> None:
        if not self.enabled:
            return
        try:
            if not self._window_created:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                self._window_created = True
            cv2.imshow(WINDOW_NAME, image)
        except cv2.error as exc:
            self._log.warning("GUI unavailable (%s) — switching to headless mode.", exc)
            self.enabled = False

    def poll_key(self, delay_ms: int) -> int:
        """Return the pressed key, or -1 when headless."""
        if not self.enabled:
            return -1
        try:
            return cv2.waitKey(delay_ms) & 0xFF
        except cv2.error:
            self.enabled = False
            return -1

    def close(self) -> None:
        if self._window_created:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


# --------------------------------------------------------------------------- #
# Session state shared by the run loops
# --------------------------------------------------------------------------- #
class Session:
    """Holds recorder / toggles so keyboard handling stays in one place."""

    def __init__(self, display: Display, save_all: bool) -> None:
        self.display = display
        self.save_all = save_all
        self.show_dashboard = config.DASHBOARD_ENABLED
        self.paused = False
        self.quit = False
        self.step = 0  # -1 previous, +1 next (image mode)
        self._writer: Optional[cv2.VideoWriter] = None
        self._writer_path: Optional[Path] = None
        self._log = get_logger()

    # ---------------- recording ---------------- #
    def toggle_recording(self, frame_shape: tuple[int, ...]) -> None:
        if self._writer is None:
            self._writer, self._writer_path = create_video_writer(frame_shape)
        else:
            self._writer.release()
            self._log.info("Recording stopped -> %s", self._writer_path)
            self._writer = None

    def write_frame(self, frame: np.ndarray) -> None:
        if self._writer is not None:
            self._writer.write(frame)

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._log.info("Recording finalised -> %s", self._writer_path)
            self._writer = None

    # ---------------- keyboard ---------------- #
    def handle_key(self, key: int, view: np.ndarray, result: FrameResult) -> None:
        if key in (ord("q"), ord("Q"), 27):          # Q / ESC
            self.quit = True
        elif key == ord(" "):                        # SPACE
            self.paused = not self.paused
        elif key in (ord("n"), ord("N")):
            self.step = 1
        elif key in (ord("p"), ord("P")):
            self.step = -1
        elif key in (ord("s"), ord("S")):
            save_image(view, config.OUTPUT_SCREENSHOT_DIR, "screenshot")
        elif key in (ord("a"), ord("A")):
            save_image(result.annotated, config.OUTPUT_IMAGES_DIR, "annotated")
        elif key in (ord("r"), ord("R")):
            self.toggle_recording(view.shape)
        elif key in (ord("d"), ord("D")):
            self.show_dashboard = not self.show_dashboard

    def pick_view(self, result: FrameResult) -> np.ndarray:
        if self.show_dashboard and result.dashboard is not None:
            return result.dashboard
        return result.annotated


# --------------------------------------------------------------------------- #
# Run loops
# --------------------------------------------------------------------------- #
def run_stream(
    capture: cv2.VideoCapture,
    session: Session,
    loop_video: bool = False,
    source_name: str = "stream",
) -> None:
    """Webcam / video-file inspection loop with triple-verification latch."""
    log = get_logger()
    system = VisionSystem()
    fps_counter = FPSCounter()
    stability = StabilityFilter()
    last_result: Optional[FrameResult] = None
    frame_index = 0

    log.info("Streaming inspection started (%s).", source_name)
    try:
        while not session.quit:
            if not session.paused or last_result is None:
                ok, frame = capture.read()
                if not ok or frame is None:
                    if loop_video:  # rewind sample video for endless demo
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        stability.reset()
                        continue
                    log.info("End of stream after %d frames.", frame_index)
                    break
                frame_index += 1
                frame = resize_to_width(frame, config.PROCESS_WIDTH)

                result = system.inspect_frame(frame, fps=fps_counter.tick())
                result.verdict = stability.update(result.verdict)  # PLC latch
                last_result = result

                if result.verdict is Verdict.FAIL:
                    log.warning(
                        "FRAME %d FAIL | defects=%d | %s",
                        frame_index, result.total_defects,
                        result.reports[0].reason if result.reports else "",
                    )
                if session.save_all:
                    save_image(result.annotated, config.OUTPUT_IMAGES_DIR, "frame")

            view = session.pick_view(last_result)
            session.display.show(view)
            session.write_frame(last_result.annotated)

            if not session.display.enabled:
                # Headless stream: video files end naturally at EOF (loop is
                # only enabled with a GUI); webcams are capped so CI/server
                # runs terminate instead of streaming forever.
                if source_name == "webcam" and frame_index >= 300:
                    log.info("Headless webcam session capped at 300 frames.")
                    break
                continue
            key = session.display.poll_key(1)
            session.handle_key(key, view, last_result)
    finally:
        capture.release()
        session.release()


def run_image_slideshow(image_paths: list[Path], session: Session) -> None:
    """Interactive dataset browser (auto-advances when headless)."""
    log = get_logger()
    system = VisionSystem()
    index = 0
    cache: dict[int, FrameResult] = {}

    log.info("Image inspection started (%d files).", len(image_paths))
    while not session.quit and image_paths:
        index %= len(image_paths)
        if index not in cache:
            path = image_paths[index]
            frame = cv2.imread(str(path))
            if frame is None:
                log.error("Unreadable image skipped: %s", path)
                image_paths.pop(index)
                continue
            frame = resize_to_width(frame, config.PROCESS_WIDTH)
            result = system.inspect_frame(frame)
            cache[index] = result
            log.info(
                "[%2d/%2d] %-28s -> %-7s defects=%d conf=%.2f (%.1f ms)",
                index + 1, len(image_paths), path.name, result.verdict.value,
                result.total_defects,
                result.reports[0].confidence if result.reports else 0.0,
                result.processing_ms,
            )
            if session.save_all:
                save_image(result.annotated, config.OUTPUT_IMAGES_DIR, path.stem)

        result = cache[index]
        view = session.pick_view(result)
        session.display.show(view)

        if not session.display.enabled:
            # Headless: walk through the whole dataset once, then stop.
            if index + 1 >= len(image_paths):
                break
            index += 1
            continue

        key = session.display.poll_key(50)
        session.handle_key(key, view, result)
        if session.step:
            index += session.step
            session.step = 0
    session.release()


def run_batch(image_paths: list[Path], session: Session) -> int:
    """
    Headless audit of a full dataset — the "First Mission" from the brief:
    process every image, save annotated results, write CSV + JSON reports
    and (when filenames carry good_/defect_ labels) print sorting accuracy.

    Returns a process exit code (0 = OK, 2 = accuracy below 100%).
    """
    log = get_logger()
    system = VisionSystem()
    rows: list[dict[str, object]] = []
    correct = labelled = 0

    log.info("Batch audit started: %d images.", len(image_paths))
    for path in image_paths:
        frame = cv2.imread(str(path))
        if frame is None:
            log.error("Unreadable image skipped: %s", path)
            continue
        frame = resize_to_width(frame, config.PROCESS_WIDTH)
        result = system.inspect_frame(frame)
        report = result.reports[0] if result.reports else None

        expected = (
            "FAIL" if path.stem.lower().startswith("defect")
            else "PASS" if path.stem.lower().startswith("good")
            else ""
        )
        if expected:
            labelled += 1
            correct += int(expected == result.verdict.value)

        rows.append(
            {
                "file": path.name,
                "verdict": result.verdict.value,
                "expected": expected or "n/a",
                "defects": result.total_defects,
                "tooth_valleys": report.tooth_gap_count if report else 0,
                "median_depth_px": round(report.median_depth_px, 2) if report else 0,
                "depth_limit_px": round(report.depth_limit_px, 2) if report else 0,
                "confidence": report.confidence if report else 0,
                "processing_ms": round(result.processing_ms, 2),
                "detail": report.reason if report else "no object found",
            }
        )
        save_image(result.annotated, config.OUTPUT_IMAGES_DIR, f"batch_{path.stem}")
        log.info(
            "%-28s -> %-7s (expected %-7s) defects=%d",
            path.name, result.verdict.value, expected or "n/a", result.total_defects,
        )

    # ---- Write reports ---------------------------------------------------
    stamp = timestamp()
    csv_path = config.OUTPUT_REPORT_DIR / f"batch_report_{stamp}.csv"
    json_path = config.OUTPUT_REPORT_DIR / f"batch_report_{stamp}.json"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["file"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "images_processed": len(rows),
        "pass": sum(r["verdict"] == "PASS" for r in rows),
        "fail": sum(r["verdict"] == "FAIL" for r in rows),
        "unknown": sum(r["verdict"] == "UNKNOWN" for r in rows),
        "labelled_images": labelled,
        "correct_classifications": correct,
        "sorting_accuracy_pct": round(100.0 * correct / labelled, 2) if labelled else None,
        "results": rows,
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    log.info("Batch report -> %s", csv_path)
    log.info("Batch report -> %s", json_path)
    if labelled:
        accuracy = 100.0 * correct / labelled
        banner = f"SORTING ACCURACY: {correct}/{labelled} = {accuracy:.1f}%"
        log.info("=" * len(banner))
        log.info(banner)
        log.info("=" * len(banner))
        return 0 if correct == labelled else 2
    return 0


# --------------------------------------------------------------------------- #
# Source resolution
# --------------------------------------------------------------------------- #
def resolve_and_run(args: argparse.Namespace) -> int:
    log = get_logger()
    display = Display(enabled=not args.no_display and not args.batch)
    session = Session(display, save_all=args.save)

    try:
        # ---------------- batch mode ----------------
        if args.batch:
            folder = args.input or config.SAMPLES_DIR
            images = list_dataset_images(folder)
            if not images:
                log.error("No images found in %s", folder)
                return 1
            return run_batch(images, session)

        # ---------------- webcam ----------------
        if args.source in ("auto", "webcam"):
            capture = open_camera(args.camera_index)
            if capture is not None:
                run_stream(capture, session, source_name="webcam")
                return 0
            if args.source == "webcam":
                log.error("Webcam requested but none is available.")
                return 1
            log.info("AUTO mode: no webcam -> falling back to sample dataset.")

        # ---------------- video file ----------------
        if args.source == "video":
            video_path = args.input or config.SAMPLE_VIDEO
            if not Path(video_path).is_file():
                log.error("Video file not found: %s", video_path)
                return 1
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                log.error("OpenCV could not open video: %s", video_path)
                return 1
            run_stream(
                capture, session,
                loop_video=display.enabled, source_name=Path(video_path).name,
            )
            return 0

        # ---------------- image folder (also the auto-fallback) ----------
        folder = args.input or config.SAMPLES_DIR
        images = list_dataset_images(folder)
        if not images:
            log.error(
                "No sample images found in %s. "
                "Run 'python tools/generate_dataset.py' to (re)create the dataset.",
                folder,
            )
            return 1
        run_image_slideshow(images, session)
        return 0

    except KeyboardInterrupt:
        log.info("Interrupted by user (Ctrl+C). Shutting down cleanly.")
        return 0
    except Exception:  # noqa: BLE001 — last-resort guard with full traceback
        log.exception("Unhandled error — see traceback above.")
        return 1
    finally:
        session.release()
        display.close()


def main() -> None:
    config.ensure_runtime_directories()
    log = get_logger()
    log.info("=" * 68)
    log.info("DecodeLabs Project 2 | Automated Quality Inspection | v1.0.0")
    log.info("=" * 68)
    args = parse_args()
    sys.exit(resolve_and_run(args))


if __name__ == "__main__":
    main()
