"""
tools/generate_dataset.py
=========================
Generates the 20-image validation dataset required by the project brief
(10 perfect control parts + 10 defective parts) plus a short simulated
conveyor-belt video, all rendered procedurally with OpenCV — no external
assets needed.

Defect types produced:
    * MISSING tooth  — a tooth is fractured off below the root circle.
    * BROKEN tooth   — a tooth is snapped at mid-height with a jagged edge.

Run from the project root:

    python tools/generate_dataset.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np

# Allow running as a plain script from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.utils import get_logger  # noqa: E402

RNG_SEED = 2026  # DecodeLabs batch year -> fully reproducible dataset

CANVAS = 640
TEETH = 20
R_TIP = 205          # tooth tip radius (px)
R_ROOT = 172         # tooth root radius (px)
R_HOLE = 46          # centre bore radius (px)
TOOTH_FRACTION = 0.48  # fraction of the angular pitch occupied by the tooth top
FLANK_FRACTION = 0.10  # fraction of the pitch used by each sloped flank
FRACTURE_DEPTH = 26    # missing tooth gouges this far below the root circle


def _radius_profile(theta: float, missing: set[int], broken: set[int]) -> float:
    """
    Radius of the gear boundary at polar angle *theta* (radians).

    The profile is a trapezoidal tooth: root -> flank up -> tip -> flank down.
    Missing teeth are replaced by a fracture gouge below the root circle;
    broken teeth are truncated at mid height.
    """
    pitch = 2.0 * np.pi / TEETH
    tooth_idx = int(theta // pitch) % TEETH
    t = (theta % pitch) / pitch  # 0..1 position within this pitch

    half_top = TOOTH_FRACTION / 2.0
    rise_start = 0.5 - half_top - FLANK_FRACTION
    rise_end = 0.5 - half_top
    fall_start = 0.5 + half_top
    fall_end = 0.5 + half_top + FLANK_FRACTION

    if tooth_idx in missing:
        # Fractured off: jagged gouge below the root circle across the tooth zone.
        if rise_start < t < fall_end:
            jag = 6.0 * np.sin(theta * 47.0)  # rough fracture surface
            return R_ROOT - FRACTURE_DEPTH + jag
        return R_ROOT

    tip = R_TIP
    if tooth_idx in broken:
        tip = (R_TIP + R_ROOT) / 2.0 - 8.0 + 4.0 * np.sin(theta * 53.0)

    if t <= rise_start or t >= fall_end:
        return R_ROOT
    if t < rise_end:  # rising flank
        f = (t - rise_start) / (rise_end - rise_start)
        return R_ROOT + f * (tip - R_ROOT)
    if t <= fall_start:  # tooth top
        return tip
    # falling flank
    f = (t - fall_start) / (fall_end - fall_start)
    return tip - f * (tip - R_ROOT)


def render_gear(
    missing: set[int] | None = None,
    broken: set[int] | None = None,
    rng: random.Random | None = None,
) -> np.ndarray:
    """Render one photorealistic-ish gear frame (BGR uint8)."""
    rng = rng or random.Random()
    missing = missing or set()
    broken = broken or set()

    rotation = rng.uniform(0.0, 2.0 * np.pi)
    cx = CANVAS // 2 + rng.randint(-14, 14)
    cy = CANVAS // 2 + rng.randint(-14, 14)

    # Dense polygon of the boundary (0.25 deg steps -> smooth contour).
    thetas = np.linspace(0.0, 2.0 * np.pi, 1440, endpoint=False)
    points = []
    for theta in thetas:
        r = _radius_profile((theta + rotation) % (2.0 * np.pi), missing, broken)
        points.append((cx + r * np.cos(theta), cy + r * np.sin(theta)))
    polygon = np.array(points, dtype=np.int32).reshape(-1, 1, 2)

    # --- Background: dark conveyor belt with vignette + texture noise -----
    yy, xx = np.mgrid[0:CANVAS, 0:CANVAS].astype(np.float32)
    gradient = 38.0 + 18.0 * (xx / CANVAS) + 8.0 * (yy / CANVAS)
    background = gradient + np.random.default_rng(rng.randrange(1 << 30)).normal(
        0.0, 5.0, (CANVAS, CANVAS)
    )
    frame = np.clip(background, 0, 255).astype(np.uint8)
    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    # --- Gear body: brushed-steel gradient fill ---------------------------
    steel = np.clip(
        165.0
        + 35.0 * np.sin(xx / 31.0 + rng.random() * 6.0)
        + 20.0 * ((yy - cy) / CANVAS),
        120,
        225,
    ).astype(np.uint8)
    steel_bgr = cv2.merge([steel, steel, np.clip(steel + 8, 0, 255).astype(np.uint8)])

    mask = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    cv2.circle(mask, (cx, cy), R_HOLE, 0, -1)  # centre bore (internal feature)

    frame[mask > 0] = steel_bgr[mask > 0]

    # Machining rings around the bore for realism.
    for ring_r in range(R_HOLE + 12, R_ROOT - 8, 14):
        cv2.circle(frame, (cx, cy), ring_r, (150, 150, 158), 1, cv2.LINE_AA)
    frame[mask == 0] = cv2.cvtColor(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
    )[mask == 0]

    # --- Global photometric noise + mild blur (real sensor look) ----------
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(
        0.0, 4.0, frame.shape
    )
    frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    return frame


def build_dataset() -> list[Path]:
    """Write the 20 validation images; return their paths in order."""
    log = get_logger()
    config.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RNG_SEED)
    written: list[Path] = []

    # 10 perfect control parts -------------------------------------------
    for i in range(1, 11):
        frame = render_gear(rng=rng)
        path = config.SAMPLES_DIR / f"good_{i:02d}.png"
        cv2.imwrite(str(path), frame)
        written.append(path)
        log.info("Rendered control part      -> %s", path.name)

    # 10 defective parts ---------------------------------------------------
    for i in range(1, 11):
        n_defects = rng.choice([1, 1, 1, 2])
        teeth_hit = set(rng.sample(range(TEETH), n_defects))
        if i % 2 == 0:  # even indices: fully missing teeth
            frame = render_gear(missing=teeth_hit, rng=rng)
            kind = "missing"
        else:           # odd indices: broken (snapped) teeth
            frame = render_gear(broken=teeth_hit, rng=rng)
            kind = "broken"
        path = config.SAMPLES_DIR / f"defect_{i:02d}_{kind}.png"
        cv2.imwrite(str(path), frame)
        written.append(path)
        log.info("Rendered defective part(%s) -> %s", kind, path.name)

    return written


def build_conveyor_video(image_paths: list[Path]) -> Path:
    """
    Assemble a short MJPG .avi that pans each part across the frame like a
    conveyor belt — used automatically when no webcam is available and for
    the --source video demo.
    """
    log = get_logger()
    path = config.SAMPLE_VIDEO
    fourcc = cv2.VideoWriter_fourcc(*config.RECORD_FOURCC)
    writer = cv2.VideoWriter(str(path), fourcc, 20.0, (CANVAS, CANVAS))
    if not writer.isOpened():
        raise IOError(f"Could not open video writer at {path}")

    hold_frames = 24  # ~1.2 s per part at 20 fps
    for img_path in image_paths:
        frame = cv2.imread(str(img_path))
        for _ in range(hold_frames):
            writer.write(frame)
    writer.release()
    log.info("Conveyor simulation video -> %s", path.name)
    return path


def main() -> None:
    images = build_dataset()
    build_conveyor_video(images)
    print(f"\nDataset ready: {len(images)} images + 1 video in {config.SAMPLES_DIR}")


if __name__ == "__main__":
    main()
