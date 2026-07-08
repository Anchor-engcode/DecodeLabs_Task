# Automated Quality Inspection (Computer Vision)

**DecodeLabs — Robotics & Automation Internship, Project 2 · Batch 2026**

A deterministic, real-time optical inspection system that watches a conveyor
belt, isolates each gear, measures its topology with convexity-defect
analysis, and issues a PLC-style **PASS / FAIL** verdict — with the defect
isolated inside a red bounding box.

> **Mission status:** `python main.py --batch` → **SORTING ACCURACY: 20/20 = 100.0%**
> on the bundled validation dataset (10 perfect control parts, 10 defective parts).

---

## 1. Project Overview

Manual inspection is limited by human physiology — inspectors fatigue and
miss millimetre-scale structural defects. This project replaces the human
eye with a computer-vision pipeline built on the classic
**Input → Process → Output (IPO)** architecture:

| IPO Stage | Image Goal | OpenCV Function | Logic / Output |
|---|---|---|---|
| Input | Flatten to intensity | `cv2.cvtColor` | 1-channel grayscale matrix |
| Pre-process | Smooth & binarize | `cv2.GaussianBlur`, `cv2.threshold` | Clean binary shape |
| Topology | Trace boundaries | `cv2.findContours` | Boundary vectors |
| Measurement | Enclose & measure gaps | `cv2.convexHull`, `cv2.convexityDefects` | 4-element defect array |
| Output | Visual & digital signal | `cv2.rectangle`, FAIL log | PLC trigger & bounding box |

## 2. Objective

Build an automated optical inspection system that can:

1. Process a **live webcam feed**, a **video file**, or an **image dataset** with OpenCV.
2. Apply image pre-processing (**Grayscale → Gaussian Blur → Thresholding**, plus morphological clean-up).
3. Compute **contours, convex hulls, convexity defects and bounding boxes** to isolate structural defects (broken / missing gear teeth).
4. Apply deterministic **PASS / FAIL tolerance-gate logic** and achieve **100 % sorting accuracy** on the 20-image validation dataset.

## 3. Folder Structure

```
gear-inspection/
├── main.py                    # Entry point — run this
├── config.py                  # ALL tunable parameters & paths (single source of truth)
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Phase 1: grayscale, blur, threshold, morphology
│   ├── contour_detection.py   # Phase 2: findContours (RETR_EXTERNAL) + convex hull
│   ├── defect_detection.py    # Phase 3: convexity defects + tolerance gate (PASS/FAIL)
│   ├── vision.py              # Orchestrator, annotations, dashboard, triple-verify latch
│   └── utils.py               # Logging, FPS, camera probing, saving helpers
├── tools/
│   └── generate_dataset.py    # Rebuilds the synthetic dataset + conveyor video
├── tests/
│   └── test_pipeline.py       # 10-test verification suite (plain python OR pytest)
├── data/
│   └── samples/               # 20-image validation dataset + conveyor_simulation.avi
├── output/
│   ├── images/                # Annotated inspection results
│   ├── video/                 # Recorded sessions (.avi, MJPG)
│   ├── screenshots/           # Manual screenshots (S key)
│   └── reports/               # Batch audit reports (.csv + .json)
├── docs/
│   └── screenshots/           # Example dashboards used below
└── logs/                      # Rotating application log
```

## 4. Installation (Windows 11 + VS Code)

```powershell
# 1) Open the project folder in VS Code, then open a terminal (Ctrl+`)

# 2) (Recommended) create a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3) Install dependencies
pip install -r requirements.txt
```

Requires **Python 3.10+** (tested on 3.10–3.12). No compiler, no WSL, no
Docker — plain `pip` wheels only.

## 5. How to Run

```powershell
python main.py
```

That single command is fully autonomous:

* **Webcam connected?** → live inspection starts immediately (DirectShow backend for fast Windows startup).
* **No webcam?** → automatic fallback to the bundled 20-image validation dataset. No file edits needed.

Explicit modes:

```powershell
python main.py --source webcam                                        # force camera
python main.py --source images --input data\samples                   # dataset browser
python main.py --source video  --input data\samples\conveyor_simulation.avi
python main.py --batch                                                # headless 20-image audit + accuracy report
python main.py --no-display --save                                    # server/CI friendly
python tools\generate_dataset.py                                      # regenerate the dataset
python tests\test_pipeline.py                                         # run the verification suite
```

### Keyboard controls (live window)

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `SPACE` | Pause / resume |
| `N` / `P` | Next / previous image (image mode) |
| `S` | Save screenshot → `output/screenshots/` |
| `A` | Save annotated frame → `output/images/` |
| `R` | Start / stop AVI recording → `output/video/` |
| `D` | Toggle 4-tile dashboard ↔ annotated-only view |

## 6. How It Works — The Computer Vision Pipeline

### Phase 1 — Isolating the signal from the noise (`src/preprocessing.py`)

Raw frames carry high-frequency sensor noise; the image matrix is
mathematically flattened before analysis:

1. **FLATTEN** — `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` converts raw photons into a single-channel intensity matrix.
2. **SMOOTH** — `cv2.GaussianBlur(gray, (5, 5), 0)` suppresses high-frequency noise. (Gaussian was chosen over Median/Bilateral as the general-purpose sensor-noise suppressor; the alternatives are documented in `config.py` and trivially swappable.)
3. **BINARIZE** — `cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)` isolates the part silhouette. Otsu auto-thresholding is enabled by default (`config.USE_OTSU`) so the cut-off self-calibrates under lighting drift; polarity is auto-corrected so the part is always white-on-black.
4. **MORPHOLOGY** — opening removes dust specks, closing fills pinholes.

### Phase 2 — Topological analysis (`src/contour_detection.py`)

Once we have a clean binarized shape we stop looking at pixels and start
looking at geometry:

1. **Find the boundary** — `cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`. `RETR_EXTERNAL` captures only the outermost boundary, ignoring internal features such as the gear's centre bore.
2. **Find the mathematical outer limit** — `hull = cv2.convexHull(contour, returnPoints=False)`. The convex hull is the "rubber band" stretched around the gear; `returnPoints=False` is **strictly required** so the hull is expressed as contour *indices*, the only format `cv2.convexityDefects` accepts.

### Phase 3 — Measuring the deviation & the Tolerance Gate (`src/defect_detection.py`)

`cv2.convexityDefects(contour, hull)` returns one 4-element vector per gap
between the contour and its hull:

```
[start_index, end_index, farthest_point_index, distance]
```

> **CRITICAL TRAP:** OpenCV returns `distance` as a fixed-point integer
> scaled by 256. The code applies the mandatory fix:
> `actual_distance = d_raw / 256.0` (see `CONVEXITY_FIXED_POINT_SCALE`).

**The gate.** A healthy gear produces one convexity defect per tooth valley,
all with near-identical geometry. The detector therefore compares every
valley against the **median of the same gear** using two criteria:

* **Depth criterion** — a fractured/missing tooth gouged below the root circle produces a valley *deeper* than `median_depth × 1.30`.
* **Span criterion** — a snapped tooth makes the hull chord bridge *two* tooth pitches, producing a chord *longer* than `median_span × 1.60`. (On a circular part, a tooth broken at mid-height barely changes valley depth — the chord span is the reliable mathematical signature, which is why the gate is dual-criterion.)

Using the gear's own median makes the gate invariant to gear size, camera
distance and rotation. A classic absolute gate (`actual_distance >
THRESHOLD_MAX`) is also available via `config.ADAPTIVE_GATE = False`.

Objects with fewer than `MIN_TOOTH_GAPS` valleys (a bolt, a coin) are
classified `UNKNOWN` rather than falsely passed.

**Triple verification (PLC routing).** In live/video mode a FAIL is only
latched after `CONSECUTIVE_FAIL_FRAMES = 3` consecutive FAIL frames
(`StabilityFilter`), mirroring the central-PLC triple-verification algorithm
described in the brief and drastically reducing false rejections versus
single-frame camera logic.

### Output — Visualizing the verdict (`src/vision.py`)

* Red defect boxes are drawn with `cv2.rectangle(img, top_left, bottom_right, (0, 0, 255), 2)`, their coordinates **dynamically derived from the `farthest_point`** of each anomalous defect, sized proportionally to defect depth, and labelled with the measured depth.
* The HUD banner shows the verdict, object count, defect count, processing time (ms) and live FPS.
* A 4-tile diagnostic dashboard shows every pipeline stage side-by-side: raw input → threshold mask → topology (contour + hull + valley points) → final verdict.

## 7. Algorithms & OpenCV Functions Used

| Purpose | Function |
|---|---|
| Grayscale conversion | `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)` |
| Noise suppression | `cv2.GaussianBlur(gray, (5, 5), 0)` |
| Binarization | `cv2.threshold(..., cv2.THRESH_BINARY [\| cv2.THRESH_OTSU])` |
| Mask clean-up | `cv2.morphologyEx` (`MORPH_OPEN`, `MORPH_CLOSE`) |
| Boundary tracing | `cv2.findContours(..., cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` |
| Object gating | `cv2.contourArea`, `cv2.boundingRect` |
| Rubber-band hull | `cv2.convexHull(contour, returnPoints=False)` |
| Gap measurement | `cv2.convexityDefects` (+ `/256.0` fixed-point fix) |
| Verdict rendering | `cv2.rectangle`, `cv2.drawContours`, `cv2.putText`, `cv2.circle` |
| Capture / recording | `cv2.VideoCapture` (CAP_DSHOW on Windows), `cv2.VideoWriter` (MJPG) |

Supporting logic: median-based statistical outlier gating (NumPy), an
exponentially-smoothed FPS estimator, a consecutive-frame FAIL latch, and
rotating-file logging.

## 8. Expected Output

Running `python main.py --batch` prints one line per image and finishes with:

```
good_10.png                  -> PASS    (expected PASS   ) defects=0
Batch report -> output\reports\batch_report_<timestamp>.csv
Batch report -> output\reports\batch_report_<timestamp>.json
================================
SORTING ACCURACY: 20/20 = 100.0%
================================
```

Every mode also produces:

* **Annotated images** in `output/images/` — contour (orange), convex hull (yellow), valley points (green/red), object bounding box (green PASS / red FAIL), red defect boxes with depth labels, HUD banner.
* **CSV + JSON reports** in `output/reports/` with verdict, defect count, valley count, median depth, calibrated limit, confidence and per-image processing time.
* **A rotating log** in `logs/inspection.log`.

## 9. Screenshots

| PASS — healthy 20-tooth gear | FAIL — two missing teeth isolated |
|---|---|
| ![PASS dashboard](docs/screenshots/dashboard_pass.png) | ![FAIL dashboard](docs/screenshots/dashboard_fail_missing_teeth.png) |

Each dashboard tile = one pipeline stage: **1.** raw input · **2.** threshold
mask · **3.** topology (contour + hull + valleys) · **4.** tolerance-gate verdict.

## 10. Testing

```powershell
python tests\test_pipeline.py     # no extra dependencies
# or, if you use pytest:
pytest tests
```

The suite verifies preprocessing invariants, hull format, the `/256`
fixed-point fix, both defect signatures (depth & span), UNKNOWN handling for
non-gear objects, the triple-verification latch, and the end-to-end
**100 % sorting-accuracy mission** — 10 tests in total.

## 11. Calibration Notes

All limits live in `config.py`:

* `DEFECT_DEPTH_RATIO` / `DEFECT_SPAN_RATIO` — adaptive gate sensitivity. Measured margins on the validation set: healthy gears peak at ratio ≈ 1.03 (depth) / 1.14 (span); defective parts start at ≈ 1.73 / 2.40 — the shipped limits (1.30 / 1.60) sit centred in that separation band.
* `USE_OTSU = False` reverts to the fixed `threshold(…, 127, …)` from the brief.
* `ADAPTIVE_GATE = False` switches to the classic absolute `THRESHOLD_MAX_PX` gate.
* `CONSECUTIVE_FAIL_FRAMES` — the PLC triple-verification depth.

## 12. Troubleshooting (Windows)

* **Camera won't open** — another app (Teams/Zoom) may own it; also check *Settings → Privacy & security → Camera*. The app automatically falls back to the dataset, so it never blocks.
* **Window doesn't appear** — ensure `opencv-python` (not `opencv-python-headless`) is installed: `pip install --force-reinstall opencv-python`.
* **Dataset missing / corrupted** — regenerate with `python tools\generate_dataset.py` (fully deterministic, seed 2026).

## 13. Future Improvements

* Dynamic per-region adaptive thresholding for uneven factory lighting.
* Real PLC output over OPC UA / Modbus TCP instead of the simulated FAIL signal.
* Tooth-count verification against a part-number specification database.
* Sub-pixel defect measurement via `cv2.cornerSubPix` on the valley points.
* A lightweight CNN fallback classifier for surface defects (scratches, corrosion) that are invisible to silhouette topology.
* Camera calibration (`cv2.calibrateCamera`) to report defect sizes in millimetres instead of pixels.

---

*DecodeLabs · Greater Lucknow, India · decodelabs.tech@gmail.com*
