"""
DecodeLabs Project 2 — Automated Quality Inspection (Computer Vision).

Public API:
    VisionSystem      end-to-end IPO inspection engine
    Verdict           PASS / FAIL / UNKNOWN enum
    StabilityFilter   triple-verification FAIL latch
"""

from src.defect_detection import Verdict
from src.vision import StabilityFilter, VisionSystem

__all__ = ["VisionSystem", "Verdict", "StabilityFilter"]
__version__ = "1.0.0"
