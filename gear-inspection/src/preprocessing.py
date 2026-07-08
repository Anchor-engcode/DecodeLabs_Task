"""
src/preprocessing.py
====================
PHASE 1 — "Isolating the signal from the noise".

Implements the exact pre-processing chain mandated by the project brief:

    FLATTEN   cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    SMOOTH    cv2.GaussianBlur(gray, (5, 5), 0)
    BINARIZE  cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

plus an industrial-grade morphological clean-up step (opening removes dust
specks, closing fills pinholes) and optional Otsu auto-thresholding for
robustness against lighting drift.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass(frozen=True)
class PreprocessResult:
    """All intermediate stages of Phase 1, kept for visual debugging."""

    gray: np.ndarray        # single-channel intensity matrix
    blurred: np.ndarray     # Gaussian-smoothed
    binary: np.ndarray      # raw thresholded silhouette
    cleaned: np.ndarray     # after morphological open/close
    threshold_used: float   # actual cut-off applied (Otsu may differ from 127)


class Preprocessor:
    """
    Stateless Phase-1 processor.

    Parameters mirror :mod:`config` but can be overridden per-instance,
    e.g. for unit tests or multi-camera rigs with different lighting.
    """

    def __init__(
        self,
        gaussian_kernel: tuple[int, int] = config.GAUSSIAN_KERNEL,
        gaussian_sigma: float = config.GAUSSIAN_SIGMA,
        threshold_value: int = config.THRESHOLD_VALUE,
        threshold_max: int = config.THRESHOLD_MAX_VALUE,
        use_otsu: bool = config.USE_OTSU,
        morph_kernel_size: int = config.MORPH_KERNEL_SIZE,
        open_iterations: int = config.MORPH_OPEN_ITERATIONS,
        close_iterations: int = config.MORPH_CLOSE_ITERATIONS,
    ) -> None:
        self._kernel_size = gaussian_kernel
        self._sigma = gaussian_sigma
        self._threshold_value = threshold_value
        self._threshold_max = threshold_max
        self._use_otsu = use_otsu
        self._morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
        )
        self._open_iter = open_iterations
        self._close_iter = close_iterations

    # ------------------------------------------------------------------ #
    def run(self, frame_bgr: np.ndarray) -> PreprocessResult:
        """
        Execute the full Phase-1 chain on a BGR frame.

        Parameters
        ----------
        frame_bgr:
            Raw camera / file frame (H x W x 3, uint8). A grayscale input
            (H x W) is accepted and handled transparently.

        Returns
        -------
        PreprocessResult
            Every intermediate image plus the threshold actually used.

        Raises
        ------
        ValueError
            If the input frame is empty.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Preprocessor received an empty frame.")

        # 1) FLATTEN — convert raw photons into a single-channel matrix.
        if frame_bgr.ndim == 3:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame_bgr.copy()

        # 2) SMOOTH — suppress high-frequency sensor noise.
        blurred = cv2.GaussianBlur(gray, self._kernel_size, self._sigma)

        # 3) BINARIZE — isolate the part silhouette from the background.
        flags = cv2.THRESH_BINARY | (cv2.THRESH_OTSU if self._use_otsu else 0)
        threshold_used, binary = cv2.threshold(
            blurred, self._threshold_value, self._threshold_max, flags
        )

        # Guarantee "object = white / background = black" regardless of scene
        # polarity: if the majority of pixels are white the polarity is
        # inverted (dark part on a bright belt) and we flip the mask.
        if float(np.count_nonzero(binary)) > binary.size * 0.5:
            binary = cv2.bitwise_not(binary)

        # 4) MORPHOLOGY — open removes dust specks, close fills pinholes.
        cleaned = binary
        if self._open_iter > 0:
            cleaned = cv2.morphologyEx(
                cleaned, cv2.MORPH_OPEN, self._morph_kernel, iterations=self._open_iter
            )
        if self._close_iter > 0:
            cleaned = cv2.morphologyEx(
                cleaned, cv2.MORPH_CLOSE, self._morph_kernel, iterations=self._close_iter
            )

        return PreprocessResult(
            gray=gray,
            blurred=blurred,
            binary=binary,
            cleaned=cleaned,
            threshold_used=float(threshold_used),
        )
