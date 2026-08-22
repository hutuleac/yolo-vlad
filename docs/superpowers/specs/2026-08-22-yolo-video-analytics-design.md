# YOLO Café Video Analytics — Design

**Date:** 2026-08-22
**Status:** Revised after review (v2)
**Scope:** Educational. Batch analysis of recorded CCTV clips (Tapo café camera). No production-grade reliability required.

## Goal

Given one or more fixed-camera café videos, produce per-video insights: people counting over time, unique visitors, dwell times, zone usage, and a staff-vs-customer split — delivered as data (parquet/JSON), charts (PNG), a written summary, and an annotated MP4.

Reference footage: `WhatsApp Video 2026-08-20 at 11.09.36.mp4` — 122 s, 2304×1296, 15 fps, h264.

**Camera geometry (verified from frame @45s):** high oblique corner view, *not* top-down. Feet are visible on the customer floor. Staff behind the counter are occluded from roughly waist down. A wall-clock OSD is burned into the top-left of the frame.

## Non-goals

- Real-time/streaming processing, NVR integration, alerts.
- Face recognition or any personal identification.
- Re-identification across separate videos (IDs are per-video only).
- Production concerns: retries, monitoring, auth, packaging, CI.

## Approach

Ultralytics + supervision:

- **ultralytics** — YOLO11 detection + ByteTrack tracking via `model.track(persist=True)`.
- **supervision** — box/label/trace annotators for the annotated video.
- **cv2.pointPolygonTest** — zone membership. No `supervision.PolygonZone`: its constructor has churned across versions, and `cv2` arrives with ultralytics anyway. Zero version coupling for the one geometric test that matters.
- **pandas + pyarrow** — track data as a DataFrame, persisted to parquet.
- **matplotlib** — charts.
- Device: `mps` if available, else `cpu` (auto-detected at runtime).

## Architecture

Two-stage pipeline. Stage 1 is expensive (model inference) and runs once per video; stage 2 is cheap (DataFrame ops) and re-runs freely while tuning analytics.

```
video.mp4 ──stage1──▶ tracks.parquet ──stage2──▶ metrics.json + charts/*.png + summary.md
     └──────annotated.mp4 (rendered during stage 1)
```

### Files

```
YOLO/
├── config.yaml              # zones, model, thresholds
├── process.py               # CLI: run [--draw-zones] [--analyze-only]
├── track.py                 # stage 1: detect + track → tracks.parquet + annotated.mp4
├── analyze.py               # stage 2: analytics + metrics.json + charts + summary.md
├── test_analyze.py          # analytics tests on synthetic track data
└── output/<video-stem>/     # per-video results
```

Four Python files. Reporting is formatting of the analytics output, so it lives in `analyze.py`; the zone click-tool is a `--draw-zones` flag on `process.py`, not its own file.

### config.yaml

```yaml
model: yolo11s.pt
imgsz: 1280            # inference size; source is 2304x1296
conf: 0.30
stride: 3              # process every Nth frame → 5 fps effective
anchor: bottom_center  # bottom_center | center — the point tested against zone polygons
start_time: "2026-08-20 09:17"   # wall clock at video t=0, read off the burned-in OSD
                                 # (optional; charts fall back to relative seconds)
min_track_seconds: 1.0 # drop shorter tracks as detector noise / reflections
staff_threshold: 0.5   # track is "staff" if >= this fraction of its frames fall in staff_zone
staff_min_seconds: 1.5  # ...and it lasts at least this long (seconds, not rows — stride-independent)

zones:
  staff_zone:    [[x, y], ...]   # includes the counter *surface*, not just the floor behind it
  customer_side: [[x, y], ...]
  entrance:      [[x, y], ...]
```

`classes` is gone — **person only**. Chairs are static and cups ID-swap constantly under ByteTrack; the resulting "mean/max count per class" was a metric with no information in it.

### Zone authoring — `--draw-zones`

`python process.py video.mp4 --draw-zones` opens a sample frame in an OpenCV window; click vertices, `n` finishes the current polygon and prompts for the next zone name, `q` writes the polygons into `config.yaml`.

Two things this must get right:

1. **Coordinate space.** 2304×1296 does not fit on screen, so the frame is displayed scaled. Clicks arrive in *display* coordinates; tracker boxes are in *source* coordinates. Divide by the display scale before writing YAML.
2. **Self-check.** After writing, re-render the saved polygons over the *full-resolution* frame and save it as `output/<stem>/zones_check.png`. If the polygon is in the wrong space, this image shows it immediately.

**Staff-zone caveat from the camera geometry:** staff behind the counter are occluded waist-down, so their box bottom lands on the counter's front edge rather than on the floor. Draw `staff_zone` to cover the counter surface and its front edge, not merely the walkable strip behind it.

## Stage 1 — Detect + Track

Loop frames with OpenCV, take every `stride`-th frame, run `model.track(persist=True, tracker="bytetrack.yaml", classes=[0])`, collect rows:

`frame_idx, video_time_s, track_id, confidence, x1, y1, x2, y2`

`video_time_s = frame_idx / source_fps`. **Both columns are stored.** Every duration downstream is computed from `video_time_s`, never from row counts — that is what keeps the arithmetic correct under any stride.

- Renders `annotated.mp4` in the same pass: boxes + IDs + zone outlines + movement trails. **Annotate at source resolution, then resize the composited frame to 1280 wide immediately before writing.** Ultralytics returns boxes in source coordinates, so annotating a pre-resized frame draws them in the wrong place; compositing first makes that impossible. Output is 1280 wide because encoding 2304×1296 costs time and buys nothing for an eyeball check.
- Unreadable/corrupt frames: skip with a warning, continue.
- Output: `output/<stem>/tracks.parquet`.

### Stride validation (required, one-off)

Stride 3 means the tracker sees 200 ms between frames instead of 66 ms. Inter-frame box motion triples, IoU association degrades, and ID switches become likelier — which inflates unique-visitor counts and fragments dwell times. `bytetrack.yaml`'s `track_buffer` is also counted in *frames*, so at 5 fps it spans 3× more wall-clock than intended.

So this is checked, not assumed: run stage 1 on the reference clip at `stride: 1` and `stride: 3`, compare unique-track count and mean dwell **with `min_track_seconds` applied to both runs** — unfiltered, stride 1 spawns 3× more spurious short tracks and looks artificially worse. Mean dwell is the cleaner discriminator: fragmentation shortens it, spurious tracks mostly do not survive the filter. Close → keep stride 3. Materially different → stride 1 is the default and the speed knob is `imgsz` instead.

## Stage 2 — Analytics (pure functions over the DataFrame)

Tracks shorter than `min_track_seconds` are dropped **once, at load**, so every metric — unique visitors and staff classification included — sees the same filtered frame. A sub-second ghost track cannot earn a staff label.

- **Zone membership** — the `anchor` point of each box, tested against each polygon with `cv2.pointPolygonTest`.
- **Staff/customer split** — per track: fraction of frames whose anchor is inside `staff_zone` ≥ `staff_threshold`, and duration ≥ `staff_min_seconds` → staff; else customer.
- **Occupancy timeline** — person count per second, **max within each 1-second bucket** (total / staff / customers).
- **Peak occupancy** — the max of that same series, plus its timestamp. Defined off the timeline so the headline number and the chart can never disagree.
- **Unique visitors** — distinct track IDs after filtering, split staff vs customers.
- **Dwell times** — per track, `video_time_s.max() - video_time_s.min()`; histogram + top dwellers.
- **Zone analytics** — per named zone: entry events (anchor crosses into polygon) and mean dwell inside.
- **Service episodes** *(soft metric)* — intervals where ≥1 customer is in `customer_side` while ≥1 staff is in `staff_zone`; count and total duration as "busy" time.

## Stage 3 — Report (inside `analyze.py`)

- `metrics.json` — all scalar metrics.
- `charts/occupancy.png` — stacked staff/customer count over time (x-axis in wall clock if `start_time` is set, else relative seconds).
- `charts/dwell_hist.png` — dwell-time histogram.
- `charts/zones.png` — per-zone entries + dwell bars.
- `summary.md` — headline numbers + chart references.

`summary.md` presents **unique visitors, occupancy, and dwell as the solid numbers**, and flags **service episodes as an approximation** — it compounds the anchor choice, both zone polygons, and the staff heuristic, so it is the first number to distrust.

## Known limitations (state these in the summary)

- **ID switches** under occlusion split one person into several tracks. `min_track_seconds` removes the fragments too short to matter; the rest inflate unique-visitor counts. Treat unique visitors as an upper bound.
- **Occlusion behind the counter** means staff anchors sit on the counter edge, not the floor — hence the staff-zone drawing rule above.
- **Reflections** in the glass fridge doors can produce spurious detections; `conf` and `min_track_seconds` are the two knobs.
- **People at the top of the stairs are ~60 px tall in source, ~33 px at `imgsz: 1280`.** `entrance` entry counts are the least reliable number in the report — check that region specifically when watching `annotated.mp4`.
- All times are relative to video start unless `start_time` is configured.

## Error handling (educational tier)

- No video files found → clear message, exit 1.
- Corrupt frames → skipped with warning.
- Zero tracks → report generated with zeros, warning printed.
- Missing/empty zone polygons → fail fast with "run --draw-zones first".
- No retries, no checkpointing: a crashed run is simply re-run.

## Testing

`test_analyze.py` — pytest over synthetic track DataFrames:

- occupancy bucketing (max-within-second, including a mid-second spike)
- the staff-fraction rule at exactly the threshold, and the `staff_min_seconds` guard
- **dwell computed from `video_time_s` deltas, not row counts** — synthesise a stride-3 frame with gaps in `frame_idx` and assert the duration is still right. This is the test that fails loudly if stride bookkeeping breaks.
- `min_track_seconds` filtering applied before unique-visitor counting
- zone entry events (including a track that enters, leaves, re-enters)
- service-episode overlap

Stage 1 is verified visually via `annotated.mp4` and `zones_check.png` — model behaviour is not cheaply assertable.

## Environment

- Python 3.12 venv via `uv` (torch wheels for 3.14 are not yet reliable).
- Deps: `ultralytics`, `supervision`, `pandas`, `pyarrow`, `matplotlib`, `pyyaml`, `pytest`, `lap` (+ `torch`, `opencv-python` pulled in by ultralytics). `lap` is *not* a ultralytics dependency but `model.track()` imports it — verified in Phase 0. Pinned set in `requirements.txt`.
- Versions are pinned in `requirements.txt` at Phase 0 and the handful of API calls named above are verified against those pins before any implementation is written.
- First run downloads `yolo11s.pt` weights (~19 MB).

## Out of scope, deliberately

No dashboard, no database, no OSD timestamp OCR (`start_time` is typed once), no model fine-tuning, no cross-video re-identification.
