"""Save / load occupancy maps in the standard map_server format.

Format (compatible with nav2_map_server, mode: trinary):
    <name>.pgm  : binary P5 image; 254 = free, 0 = occupied, 205 = unknown.
                  Image row 0 is the TOP of the picture, which corresponds to
                  the MAXIMUM y of the map, so rows are flipped on save/load.
    <name>.yaml : image, mode, resolution, origin [x, y, yaw], negate,
                  occupied_thresh, free_thresh.
"""
from __future__ import annotations

import logging
import os
from typing import Tuple

import numpy as np
import yaml

_LOG = logging.getLogger(__name__)

PGM_FREE = 254
PGM_OCC = 0
PGM_UNKNOWN = 205


def save_map(
    values: np.ndarray,
    resolution: float,
    origin_x: float,
    origin_y: float,
    directory: str,
    name: str = "maze",
) -> Tuple[str, str]:
    """Write a trinary occupancy array (-1/0/100, shape HxW, row 0 = min y).

    Returns (pgm_path, yaml_path). Raises OSError on unwritable directory.
    """
    directory = os.path.expanduser(directory)
    os.makedirs(directory, exist_ok=True)
    pgm_path = os.path.join(directory, f"{name}.pgm")
    yaml_path = os.path.join(directory, f"{name}.yaml")

    img = np.full(values.shape, PGM_UNKNOWN, dtype=np.uint8)
    img[values == 0] = PGM_FREE
    img[values == 100] = PGM_OCC
    img = np.flipud(img)  # map row 0 (min y) -> bottom row of the image

    h, w = img.shape
    with open(pgm_path, "wb") as f:
        f.write(f"P5\n# DecodeLabs Project 3 map\n{w} {h}\n255\n".encode())
        f.write(img.tobytes())

    meta = {
        "image": f"{name}.pgm",
        "mode": "trinary",
        "resolution": float(resolution),
        "origin": [float(origin_x), float(origin_y), 0.0],
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
    }
    with open(yaml_path, "w") as f:
        yaml.safe_dump(meta, f, default_flow_style=None, sort_keys=False)
    _LOG.info("map saved: %s (%dx%d @ %.2fm)", pgm_path, w, h, resolution)
    return pgm_path, yaml_path


def _read_pgm(path: str) -> np.ndarray:
    """Minimal binary (P5) PGM reader supporting '#' comments."""
    with open(path, "rb") as f:
        data = f.read()

    tokens = []
    i = 0
    while len(tokens) < 4:
        # skip whitespace
        while i < len(data) and data[i : i + 1].isspace():
            i += 1
        if data[i : i + 1] == b"#":  # comment to end of line
            while i < len(data) and data[i : i + 1] != b"\n":
                i += 1
            continue
        start = i
        while i < len(data) and not data[i : i + 1].isspace():
            i += 1
        tokens.append(data[start:i])
    if tokens[0] != b"P5":
        raise ValueError(f"{path}: only binary P5 PGM is supported")
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    if maxval > 255:
        raise ValueError(f"{path}: 16-bit PGM not supported")
    i += 1  # single whitespace after maxval
    pixels = np.frombuffer(data[i : i + w * h], dtype=np.uint8)
    if pixels.size != w * h:
        raise ValueError(f"{path}: truncated pixel data")
    return pixels.reshape((h, w))


def load_map(yaml_path: str) -> Tuple[np.ndarray, float, float, float]:
    """Load a map_server YAML+PGM pair.

    Returns (values HxW int8 with row 0 = min y, resolution, origin_x,
    origin_y) using -1/0/100 semantics.
    """
    yaml_path = os.path.expanduser(yaml_path)
    with open(yaml_path, "r") as f:
        meta = yaml.safe_load(f)
    img_path = meta["image"]
    if not os.path.isabs(img_path):
        img_path = os.path.join(os.path.dirname(yaml_path), img_path)

    img = _read_pgm(img_path).astype(np.float32)
    if int(meta.get("negate", 0)):
        p_occ = img / 255.0
    else:
        p_occ = (255.0 - img) / 255.0

    occupied_thresh = float(meta.get("occupied_thresh", 0.65))
    free_thresh = float(meta.get("free_thresh", 0.196))
    values = np.full(img.shape, -1, dtype=np.int8)
    values[p_occ > occupied_thresh] = 100
    values[p_occ < free_thresh] = 0
    values = np.flipud(values)  # image top row -> max y; we want row 0 = min y

    origin = meta.get("origin", [0.0, 0.0, 0.0])
    return values, float(meta["resolution"]), float(origin[0]), float(origin[1])
