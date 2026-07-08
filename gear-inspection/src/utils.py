"""
src/utils.py
============
Cross-cutting utilities: logging setup, FPS measurement, timing,
camera probing with graceful fallback, and filesystem helpers.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config

_LOGGER_NAME = "gear_inspection"


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def setup_logging() -> logging.Logger:
    """
    Configure a rotating file logger plus (optionally) a console handler.

    Returns
    -------
    logging.Logger
        The application-wide logger instance. Safe to call multiple times.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    if logger.handlers:  # already configured
        return logger

    logger.setLevel(getattr(logging, config.LOG_LEVEL.upper(), logging.INFO))
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(module)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        config.LOG_FILE,
        maxBytes=config.LOG_MAX_BYTES,
        backupCount=config.LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if config.LOG_TO_CONSOLE:
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        logger.addHandler(console)

    return logger


def get_logger() -> logging.Logger:
    """Return the shared application logger (configuring it on first use)."""
    return setup_logging()


# --------------------------------------------------------------------------- #
# Timing helpers
# --------------------------------------------------------------------------- #
class FPSCounter:
    """
    Exponentially-smoothed frames-per-second estimator.

    A moving average keeps the on-screen FPS readable instead of flickering
    with every frame.
    """

    def __init__(self, smoothing: float = 0.9) -> None:
        self._smoothing = smoothing
        self._last_tick: Optional[float] = None
        self._fps: float = 0.0

    def tick(self) -> float:
        """Register one processed frame; return the smoothed FPS."""
        now = time.perf_counter()
        if self._last_tick is not None:
            dt = now - self._last_tick
            if dt > 0:
                instant = 1.0 / dt
                self._fps = (
                    instant
                    if self._fps == 0.0
                    else self._smoothing * self._fps + (1.0 - self._smoothing) * instant
                )
        self._last_tick = now
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps


class Stopwatch:
    """Context manager measuring elapsed wall-clock time in milliseconds."""

    def __enter__(self) -> "Stopwatch":
        self._start = time.perf_counter()
        self.elapsed_ms: float = 0.0
        return self

    def __exit__(self, *_exc) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


# --------------------------------------------------------------------------- #
# GUI availability
# --------------------------------------------------------------------------- #
def gui_available() -> bool:
    """
    Report whether ``cv2.imshow`` can be used safely.

    * Windows / macOS: HighGUI is native — always available.
    * Linux: Qt-based HighGUI hard-aborts the process (SIGABRT) when no X11 /
      Wayland display exists, so we must check the environment BEFORE ever
      calling ``cv2.namedWindow``. Headless OpenCV builds are also detected.
    """
    import os

    if not (config.IS_WINDOWS or sys.platform == "darwin"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return False
    # Headless wheels (opencv-python-headless) ship without HighGUI.
    return hasattr(cv2, "namedWindow")


def _quiet_opencv_logs() -> None:
    """Silence OpenCV's internal backend chatter during camera probing."""
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except AttributeError:
        pass


def _restore_opencv_logs() -> None:
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_WARNING)
    except AttributeError:
        pass


# --------------------------------------------------------------------------- #
# Camera / source probing
# --------------------------------------------------------------------------- #
def open_camera(index: int = config.CAMERA_INDEX) -> Optional[cv2.VideoCapture]:
    """
    Try to open a webcam and verify it actually delivers frames.

    On Windows the DirectShow backend is used first (fast, reliable),
    falling back to the default backend. Returns ``None`` if no working
    camera is found so the caller can fall back to the sample dataset —
    this is what makes ``python main.py`` run out-of-the-box everywhere.
    """
    log = get_logger()
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if config.IS_WINDOWS else [cv2.CAP_ANY]

    _quiet_opencv_logs()
    try:
        return _probe_backends(index, backends, log)
    finally:
        _restore_opencv_logs()


def _probe_backends(
    index: int, backends: list[int], log: logging.Logger
) -> Optional[cv2.VideoCapture]:
    """Try each capture backend; return the first that delivers real frames."""
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue

        # Verify frames arrive within the probe timeout.
        deadline = time.perf_counter() + config.CAMERA_PROBE_TIMEOUT_S
        ok = False
        while time.perf_counter() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                break
        if ok:
            # Discard warm-up frames so auto-exposure settles.
            for _ in range(config.CAMERA_WARMUP_FRAMES):
                cap.read()
            log.info("Webcam %d opened (backend=%s).", index, backend)
            return cap
        cap.release()

    log.warning("No working webcam found at index %d.", index)
    return None


def list_dataset_images(folder: Path) -> list[Path]:
    """Return every image file in *folder*, sorted for deterministic order."""
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in config.IMAGE_EXTENSIONS and p.is_file()
    )


def resize_to_width(frame: np.ndarray, width: Optional[int]) -> np.ndarray:
    """Resize *frame* to a target width preserving aspect (no-op if width None)."""
    if width is None or frame.shape[1] <= width:
        return frame
    scale = width / frame.shape[1]
    new_size = (width, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# Saving helpers
# --------------------------------------------------------------------------- #
def timestamp() -> str:
    """Filesystem-safe timestamp, millisecond precision."""
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def save_image(image: np.ndarray, directory: Path, prefix: str) -> Optional[Path]:
    """
    Save *image* as ``<prefix>_<timestamp>.png`` inside *directory*.

    Returns the written path, or ``None`` on failure (logged, never raises —
    a failed screenshot must never crash a production line).
    """
    log = get_logger()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{prefix}_{timestamp()}.png"
        if not cv2.imwrite(str(path), image):
            raise IOError(f"cv2.imwrite returned False for {path}")
        log.info("Saved image -> %s", path)
        return path
    except Exception as exc:  # noqa: BLE001 - deliberate catch-all with logging
        log.error("Failed to save image (%s): %s", prefix, exc)
        return None


def create_video_writer(
    frame_shape: tuple[int, int, int],
    directory: Path = config.OUTPUT_VIDEO_DIR,
    prefix: str = "session",
) -> tuple[Optional[cv2.VideoWriter], Optional[Path]]:
    """
    Build an MJPG ``.avi`` writer sized to *frame_shape* (h, w, c).

    MJPG/AVI is chosen because it encodes on stock Windows 11 without any
    extra codec packs.
    """
    log = get_logger()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        h, w = frame_shape[:2]
        path = directory / f"{prefix}_{timestamp()}.avi"
        fourcc = cv2.VideoWriter_fourcc(*config.RECORD_FOURCC)
        writer = cv2.VideoWriter(str(path), fourcc, config.RECORD_FPS, (w, h))
        if not writer.isOpened():
            raise IOError("VideoWriter failed to open")
        log.info("Recording started -> %s", path)
        return writer, path
    except Exception as exc:  # noqa: BLE001
        log.error("Could not create video writer: %s", exc)
        return None, None
