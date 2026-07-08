"""
tests/test_pipeline.py
======================
Self-contained verification suite. Runs with plain Python (no pytest needed):

    python tests/test_pipeline.py

...but the functions are also pytest-compatible:

    pytest tests/

Covers:
    1. Phase-1 preprocessing invariants (shape, polarity, threshold).
    2. Phase-2 contour extraction + hull (returnPoints=False format).
    3. Phase-3 convexity trap fix (/256) and PASS/FAIL gate.
    4. Triple-verification stability latch.
    5. End-to-end 20-image dataset audit -> must reach 100% accuracy.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.contour_detection import ContourAnalyzer  # noqa: E402
from src.defect_detection import GearDefectDetector, Verdict  # noqa: E402
from src.preprocessing import Preprocessor  # noqa: E402
from src.utils import list_dataset_images  # noqa: E402
from src.vision import StabilityFilter, VisionSystem  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _load(name: str) -> np.ndarray:
    path = config.SAMPLES_DIR / name
    frame = cv2.imread(str(path))
    assert frame is not None, (
        f"Sample {name} missing — run 'python tools/generate_dataset.py' first."
    )
    return frame


# --------------------------------------------------------------------------- #
# 1. Preprocessing
# --------------------------------------------------------------------------- #
def test_preprocessing_stages() -> None:
    frame = _load("good_01.png")
    result = Preprocessor().run(frame)

    assert result.gray.ndim == 2, "grayscale must be single-channel"
    assert result.cleaned.dtype == np.uint8
    assert set(np.unique(result.cleaned)).issubset({0, 255}), "mask must be binary"
    # Object must be white-on-black (polarity guarantee).
    white_ratio = np.count_nonzero(result.cleaned) / result.cleaned.size
    assert 0.05 < white_ratio < 0.5, f"unexpected white ratio {white_ratio:.2f}"
    assert result.threshold_used > 0


def test_preprocessing_rejects_empty_frame() -> None:
    try:
        Preprocessor().run(np.empty(0, dtype=np.uint8))
    except ValueError:
        return
    raise AssertionError("empty frame must raise ValueError")


# --------------------------------------------------------------------------- #
# 2. Contours
# --------------------------------------------------------------------------- #
def test_contour_extraction() -> None:
    frame = _load("good_02.png")
    mask = Preprocessor().run(frame).cleaned
    objects = ContourAnalyzer().find_objects(mask)

    assert len(objects) == 1, f"expected exactly one gear, got {len(objects)}"
    obj = objects[0]
    assert obj.area > 10_000
    # returnPoints=False -> hull expressed as *indices* (required by defects).
    assert obj.hull_indices.dtype in (np.int32, np.int64)
    x, y, w, h = obj.bounding_box
    assert w > 0 and h > 0


def test_empty_mask_yields_no_objects() -> None:
    blank = np.zeros((480, 640), dtype=np.uint8)
    assert ContourAnalyzer().find_objects(blank) == []


# --------------------------------------------------------------------------- #
# 3. Defect gate
# --------------------------------------------------------------------------- #
def test_good_gear_passes() -> None:
    frame = _load("good_03.png")
    mask = Preprocessor().run(frame).cleaned
    obj = ContourAnalyzer().find_objects(mask)[0]
    report = GearDefectDetector().analyze(obj)

    assert report.verdict is Verdict.PASS, report.reason
    assert report.tooth_gap_count == 20, "healthy gear has one valley per tooth"
    assert not report.anomalies
    assert 0.5 <= report.confidence <= 1.0


def test_missing_tooth_fails_on_depth() -> None:
    frame = _load("defect_02_missing.png")
    mask = Preprocessor().run(frame).cleaned
    obj = ContourAnalyzer().find_objects(mask)[0]
    report = GearDefectDetector().analyze(obj)

    assert report.verdict is Verdict.FAIL, report.reason
    assert report.anomalies, "missing tooth must be isolated"
    assert any("depth" in gap.trigger for gap in report.anomalies)
    # The /256 fix: depths must be in plausible pixel range, not the raw
    # fixed-point range (which would be ~256x larger).
    assert all(g.depth_px < 200 for g in report.gaps), "raw /256 trap not applied!"


def test_broken_tooth_fails_on_span() -> None:
    frame = _load("defect_01_broken.png")
    mask = Preprocessor().run(frame).cleaned
    obj = ContourAnalyzer().find_objects(mask)[0]
    report = GearDefectDetector().analyze(obj)

    assert report.verdict is Verdict.FAIL, report.reason
    assert any("span" in gap.trigger for gap in report.anomalies), (
        "broken tooth is geometrically a span outlier"
    )


def test_non_gear_object_is_unknown() -> None:
    # A plain bright square has no tooth valleys -> UNKNOWN, never PASS.
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (200, 140), (440, 360), (200, 200, 200), -1)
    mask = Preprocessor().run(frame).cleaned
    objects = ContourAnalyzer().find_objects(mask)
    assert objects, "square must be detected as an object"
    report = GearDefectDetector().analyze(objects[0])
    assert report.verdict is Verdict.UNKNOWN, report.reason


# --------------------------------------------------------------------------- #
# 4. Triple verification
# --------------------------------------------------------------------------- #
def test_stability_filter_latches_after_three_fails() -> None:
    latch = StabilityFilter(required=3)
    assert latch.update(Verdict.FAIL) is Verdict.PASS   # 1st fail suppressed
    assert latch.update(Verdict.FAIL) is Verdict.PASS   # 2nd fail suppressed
    assert latch.update(Verdict.FAIL) is Verdict.FAIL   # 3rd fail latches
    assert latch.update(Verdict.PASS) is Verdict.PASS   # recovery resets
    assert latch.update(Verdict.FAIL) is Verdict.PASS   # streak restarted


# --------------------------------------------------------------------------- #
# 5. End-to-end mission: 100% sorting accuracy on the validation dataset
# --------------------------------------------------------------------------- #
def test_full_dataset_sorting_accuracy() -> None:
    system = VisionSystem()
    images = [
        p for p in list_dataset_images(config.SAMPLES_DIR)
        if p.stem.startswith(("good_", "defect_"))
    ]
    assert len(images) == 20, f"expected the 20-image dataset, found {len(images)}"

    wrong: list[str] = []
    for path in images:
        frame = cv2.imread(str(path))
        result = system.inspect_frame(frame)
        expected = Verdict.FAIL if path.stem.startswith("defect") else Verdict.PASS
        if result.verdict is not expected:
            wrong.append(f"{path.name}: expected {expected.value}, got {result.verdict.value}")
        assert result.annotated is not None and result.dashboard is not None

    assert not wrong, "Sorting accuracy below 100%:\n  " + "\n  ".join(wrong)


# --------------------------------------------------------------------------- #
# Plain-python runner
# --------------------------------------------------------------------------- #
def _run_all() -> int:
    tests = [obj for name, obj in globals().items()
             if name.startswith("test_") and callable(obj)]
    passed = 0
    for test in tests:
        label = test.__name__
        try:
            test()
        except Exception:  # noqa: BLE001
            print(f"[FAIL] {label}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"[ OK ] {label}")
    print(f"\n{passed}/{len(tests)} tests passed.")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(_run_all())
