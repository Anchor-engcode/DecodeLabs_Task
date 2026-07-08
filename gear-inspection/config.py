"""
config.py
=========
Central configuration for the DecodeLabs Automated Quality Inspection system.

Every tunable parameter of the vision pipeline lives here so that the system
can be re-calibrated for a new part / camera / lighting rig WITHOUT touching
any algorithm code (a hard requirement on real factory floors).

All paths are built with ``pathlib`` so they work identically on
Windows 11, macOS and Linux.
"""

from __future__ import annotations

import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# 1. PROJECT PATHS
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLES_DIR: Path = DATA_DIR / "samples"          # 20-image validation dataset
SAMPLE_VIDEO: Path = SAMPLES_DIR / "conveyor_simulation.avi"

OUTPUT_DIR: Path = PROJECT_ROOT / "output"
OUTPUT_IMAGES_DIR: Path = OUTPUT_DIR / "images"       # annotated stills
OUTPUT_VIDEO_DIR: Path = OUTPUT_DIR / "video"         # recorded sessions
OUTPUT_SCREENSHOT_DIR: Path = OUTPUT_DIR / "screenshots"
OUTPUT_REPORT_DIR: Path = OUTPUT_DIR / "reports"      # CSV / JSON batch reports

LOG_DIR: Path = PROJECT_ROOT / "logs"
LOG_FILE: Path = LOG_DIR / "inspection.log"

# Extensions accepted when scanning an image dataset folder.
IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")

# --------------------------------------------------------------------------- #
# 2. INPUT / CAPTURE  (IPO stage 1)
# --------------------------------------------------------------------------- #
# Camera index probed in "auto" mode. On Windows, DirectShow (CAP_DSHOW)
# opens far faster and avoids the MSMF warm-up delay.
CAMERA_INDEX: int = 0
CAMERA_WARMUP_FRAMES: int = 5      # frames discarded while auto-exposure settles
CAMERA_PROBE_TIMEOUT_S: float = 3.0

IS_WINDOWS: bool = sys.platform.startswith("win")

# Frames are resized so the pipeline runs at a predictable speed regardless
# of the native camera resolution. Set to None to disable resizing.
PROCESS_WIDTH: int | None = 960

# --------------------------------------------------------------------------- #
# 3. PRE-PROCESSING  (Phase 1: "Isolating the signal from the noise")
# --------------------------------------------------------------------------- #
GAUSSIAN_KERNEL: tuple[int, int] = (5, 5)   # per project spec: cv2.GaussianBlur(gray,(5,5),0)
GAUSSIAN_SIGMA: float = 0.0

# Fixed binary threshold per the project spec (cv2.threshold(blurred, 127, 255, ...)).
# When USE_OTSU is True the 127 value is replaced by Otsu's automatically
# computed optimum — far more robust to real-world lighting drift.
THRESHOLD_VALUE: int = 127
THRESHOLD_MAX_VALUE: int = 255
USE_OTSU: bool = True

# Morphological clean-up of the binary mask (removes dust specks / fills pinholes).
MORPH_KERNEL_SIZE: int = 5
MORPH_OPEN_ITERATIONS: int = 1
MORPH_CLOSE_ITERATIONS: int = 2

# --------------------------------------------------------------------------- #
# 4. TOPOLOGY / CONTOURS  (Phase 2)
# --------------------------------------------------------------------------- #
# Contours smaller than this fraction of the frame area are treated as noise.
MIN_CONTOUR_AREA_RATIO: float = 0.005
# Absolute floor so tiny frames don't accept dust as an "object".
MIN_CONTOUR_AREA_PX: float = 400.0

# --------------------------------------------------------------------------- #
# 5. TOLERANCE GATE  (Phase 3: convexity-defect analysis)
# --------------------------------------------------------------------------- #
# OpenCV CRITICAL TRAP (per project spec): cv2.convexityDefects returns the
# depth as a fixed-point integer scaled by 256. All depths below are expressed
# in *actual pixels*, i.e. AFTER dividing the raw value by this constant.
CONVEXITY_FIXED_POINT_SCALE: float = 256.0

# Gaps shallower than this (in px) are sensor noise, not tooth valleys.
MIN_GAP_DEPTH_PX: float = 4.0

# --- Adaptive dual-criterion gate -----------------------------------------
# A healthy gear produces one convexity defect per tooth valley, all with a
# very consistent depth and chord span. A broken / missing tooth collapses
# the geometry, producing a defect whose depth and/or span is a clear
# statistical outlier versus the median of its own gear. Using the gear's
# own median as the baseline makes the gate invariant to gear size, camera
# distance and rotation.
DEFECT_DEPTH_RATIO: float = 1.30     # FAIL if depth  > median_depth * ratio
DEFECT_SPAN_RATIO: float = 1.60      # FAIL if chord  > median_span  * ratio

# --- Absolute fallback gate ------------------------------------------------
# If ADAPTIVE_GATE is False the system behaves exactly like the slide deck:
# a single calibrated THRESHOLD_MAX in pixels.
ADAPTIVE_GATE: bool = True
THRESHOLD_MAX_PX: float = 40.0

# A gear must present at least this many tooth valleys to be analysable;
# otherwise the object is classified as UNKNOWN (e.g. a bolt on the belt).
MIN_TOOTH_GAPS: int = 6

# --- Triple verification (per project spec: "Why route to a PLC?") ---------
# In live/video mode a FAIL is only latched after N consecutive FAIL frames,
# which industrial testing shows dramatically reduces false rejections.
CONSECUTIVE_FAIL_FRAMES: int = 3

# --------------------------------------------------------------------------- #
# 6. OUTPUT / VISUALISATION
# --------------------------------------------------------------------------- #
COLOR_PASS = (80, 200, 60)      # BGR green
COLOR_FAIL = (0, 0, 255)        # BGR red   (per spec: cv2.rectangle(..., (0,0,255), 2))
COLOR_INFO = (255, 200, 0)      # BGR cyan-ish
COLOR_CONTOUR = (255, 160, 0)   # BGR blue-orange
COLOR_HULL = (0, 220, 255)      # BGR yellow
COLOR_TEXT = (245, 245, 245)

BOX_THICKNESS: int = 2
DEFECT_BOX_MIN_SIZE: int = 36   # min side (px) of the red defect bounding box
DEFECT_BOX_DEPTH_FACTOR: float = 2.2  # box side scales with defect depth

FONT_SCALE: float = 0.55
DASHBOARD_ENABLED: bool = True  # 2x2 mosaic (original/threshold/topology/verdict)
DASHBOARD_TILE_WIDTH: int = 640

# Video recording settings (MJPG inside .avi is codec-safe on stock Windows 11).
RECORD_FOURCC: str = "MJPG"
RECORD_FPS: float = 20.0

# --------------------------------------------------------------------------- #
# 7. LOGGING
# --------------------------------------------------------------------------- #
LOG_LEVEL: str = "INFO"
LOG_TO_CONSOLE: bool = True
LOG_MAX_BYTES: int = 1_000_000
LOG_BACKUP_COUNT: int = 3


def ensure_runtime_directories() -> None:
    """Create every directory the application writes to (idempotent)."""
    for directory in (
        OUTPUT_IMAGES_DIR,
        OUTPUT_VIDEO_DIR,
        OUTPUT_SCREENSHOT_DIR,
        OUTPUT_REPORT_DIR,
        LOG_DIR,
        SAMPLES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
