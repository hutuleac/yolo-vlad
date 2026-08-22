# YOLO Café Video Analytics — Design

**Date:** 2026-08-22
**Status:** Draft for review
**Scope:** Educational. Batch analysis of recorded CCTV clips (Tapo café camera). No production-grade reliability required.

## Goal

Given one or more fixed-camera café videos, produce per-video insights: people counting over time, unique visitors, dwell times, zone usage, a staff-vs-customer split, and detected objects — delivered as data (parquet/JSON), charts (PNG), a written summary, and an annotated MP4.

Reference footage: `WhatsApp Video 2026-08-20 at 11.09.36.mp4` — 122 s, 2304×1296, 15 fps, h264, fixed overhead counter view.

## Non-goals

- Real-time/streaming processing, NVR integration, alerts.
- Face recognition or any personal identification.
- Re-identification across separate videos (IDs are per-video only).
- Production concerns: retries, monitoring, auth, packaging, CI.

## Approach

Ultralytics + supervision (approved option A):

- **ultralytics** — YOLO11 detection + ByteTrack tracking via `model.track(persist=True)`.
- **supervision** — zone polygons, trail/box/label annotators for the annotated video.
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
├── config.yaml              # camera zones, model, thresholds, classes to track
├── process.py               # CLI entry: python process.py <video-or-folder>
├── stage1_track.py          # detect + track → tracks.parquet + annotated.mp4
├── stage2_analyze.py        # pure analytics functions on the tracks DataFrame
├── stage3_report.py         # metrics.json, charts, summary.md
├── test_analyze.py          # analytics tests on synthetic track data
└── output/<video-stem>/     # per-video results
```

### config.yaml

```yaml
model: yolo11s.pt
imgsz: 1280          # inference size; source is 2304x1296
conf: 0.30
classes: [0, 39, 41, 56]   # person, bottle, cup, chair
staff_zone: [[123, 45], ...]   # polygon behind the counter — coordinates filled during
                               # implementation, verified visually via --preview before first run
zones:                         # named polygons for entries/dwell (customer side, register, ...)
  customer_side: [[...]]
staff_threshold: 0.5       # track is "staff" if >= this fraction of its frames fall in staff_zone
```

Zones are hand-defined once for this camera angle (polygon vertex lists in config). A `--preview` flag renders the zones over a sample frame so they can be verified visually before a full run.

## Stage 1 — Detect + Track

Loop frames (OpenCV via supervision), run `model.track(persist=True, tracker="bytetrack.yaml")`, collect rows:

`video_time_s, frame_idx, track_id, class_name, confidence, x1, y1, x2, y2`

- Persons and configured object classes are tracked in one pass; analytics focus on `person`, object classes are reported as counts.
- Simultaneously render `annotated.mp4`: boxes + IDs + zone outlines + movement trails (supervision annotators). This is the eyeball-check artifact.
- Unreadable/corrupt frames: skip with a warning, continue.
- Output: `output/<stem>/tracks.parquet`.

## Stage 2 — Analytics (pure functions over the DataFrame)

- **Occupancy timeline** — person count per second (total / staff / customers).
- **Unique visitors** — distinct track IDs, split staff vs customers.
- **Staff/customer split** — per track, fraction of frames inside `staff_zone` ≥ `staff_threshold` → staff; else customer.
- **Dwell times** — per-track duration (last frame − first frame); histogram + top dwellers.
- **Zone analytics** — per named zone: entry events (track enters polygon) and mean dwell inside.
- **Peak occupancy** — max concurrent persons + timestamp.
- **Service episodes** (educational approximation) — intervals where ≥1 customer is in `customer_side` while ≥1 staff is in `staff_zone`; count and total duration as "busy" time.
- **Object counts** — mean/max count per tracked object class over time.

## Stage 3 — Report

- `metrics.json` — all scalar metrics.
- `charts/occupancy.png` — stacked staff/customer count over time.
- `charts/dwell_hist.png` — dwell-time histogram.
- `charts/zones.png` — per-zone entries + dwell bars.
- `summary.md` — human-readable one-pager: headline numbers + chart references.

## Error handling (educational tier)

- No video files found → clear message, exit 1.
- Corrupt frames → skipped with warning.
- Zero tracks (empty scene / bad config) → report generated with zeros, warning printed.
- No retries, no checkpointing: a crashed run is simply re-run.

## Testing

`test_analyze.py` — pytest, synthetic track DataFrames covering: occupancy counting, the staff-fraction rule (boundary at threshold exactly), dwell computation, zone entry events, service-episode overlap. Stage 1 is verified visually via the annotated MP4 (no unit tests — model behavior isn't assertable cheaply).

## Environment

- Python 3.12 venv (homebrew `python3.12`; torch wheels for 3.14 are not yet reliable).
- Deps: `ultralytics`, `supervision`, `pandas`, `pyarrow`, `matplotlib`, `pyyaml`, `pytest`, plus `torch` (pulled in by ultralytics; MPS build).
- First run downloads `yolo11s.pt` weights (~19 MB).

## Out of scope, deliberately

No dashboard, no database, no per-camera config discovery, no model fine-tuning. If zone drawing by clicking becomes painful, a tiny OpenCV click-tool can be added later.
