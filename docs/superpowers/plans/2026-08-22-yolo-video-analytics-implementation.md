# YOLO Café Video Analytics — Implementation Plan

**Date:** 2026-08-22
**Spec:** `docs/superpowers/specs/2026-08-22-yolo-video-analytics-design.md` (v2)
**Target:** 4 Python files + config, working end-to-end on the reference clip.

Phases are sequential; each ends with a check that either passes or sends you back. Nothing downstream is written before its upstream check is green.

---

## Phase 0 — Environment and API verification

Nothing is installed yet, so no API signature in this plan is trusted until it runs.

```bash
uv venv --python 3.12
uv pip install ultralytics supervision pandas pyarrow matplotlib pyyaml pytest
uv pip freeze > requirements.txt
```

Then one throwaway script that proves the four calls the implementation depends on:

1. `YOLO("yolo11s.pt")` loads, weights download, and `.track(frame, persist=True, classes=[0], device=...)` returns boxes with `.id` populated.
2. Device selection: `torch.backends.mps.is_available()` → `"mps"`, else `"cpu"`.
3. The supervision annotators actually present in the installed version (`BoxAnnotator` / `LabelAnnotator` / `TraceAnnotator` names have moved between releases) — and `sv.Detections.from_ultralytics(result)`.
   **Also print `result.boxes.xyxy` next to `frame.shape`** to confirm boxes come back in source coordinates, not inference-resized ones. Phase 2's annotation order depends on the answer.
4. `cv2.pointPolygonTest(np.array(poly, np.int32), (x, y), False) >= 0`.

**Check:** the script prints a track ID and a True/False polygon test. Correct the spec's API names from what actually ran, then delete the script.

**Why first:** every later phase names these calls. Finding out in Phase 3 that an annotator was renamed means rewriting code that was never necessary.

---

## Phase 1 — config.yaml + `--draw-zones`

Write `config.yaml` with everything except the polygons, then the click-tool in `process.py`.

Tool behaviour:
- Grab a representative frame (`--frame-at 45` seconds; the reference clip has both a barista and a customer visible at 45 s).
- Display scaled to fit (`scale = 1280 / width`), collect clicks via `cv2.setMouseCallback`.
- **Divide every click by `scale` before storing.** This is the bug that eats an afternoon.
- `n` = finish polygon, prompt for the next zone name on stdin; `q` = write `zones:` into `config.yaml` and exit.
- Before exiting, re-render the saved polygons over the **full-resolution** frame → `output/<stem>/zones_check.png`.

Draw three zones: `staff_zone`, `customer_side`, `entrance`.

**Check:** open `zones_check.png`. Polygons sit where you clicked, at full resolution. `staff_zone` covers the counter surface and its front edge — not just the floor behind it — because staff are occluded waist-down and their box bottom lands on that edge. Confirm there is visible daylight between that edge and where a customer's feet land at the counter; `staff_threshold: 0.5` should absorb the rest.

**Gate:** do not start Phase 2 until this image is right. Every zone metric in the project inherits this file.

---

## Phase 2 — `track.py` (stage 1)

```python
def track_video(video_path, cfg) -> Path:  # returns tracks.parquet
```

- `cv2.VideoCapture`; read every frame, run inference only on `frame_idx % stride == 0`.
- `model.track(frame, persist=True, classes=[0], conf=cfg.conf, imgsz=cfg.imgsz, device=dev, tracker="bytetrack.yaml", verbose=False)`.
- Rows: `frame_idx, video_time_s, track_id, confidence, x1, y1, x2, y2`, with `video_time_s = frame_idx / source_fps`. **Store both** — durations come from `video_time_s`, forever.
- Skip detections with `id is None` (ByteTrack emits unconfirmed boxes).
- Corrupt frame → warn, continue.
- Annotated video: **annotate the full-resolution frame, then resize the composited result to 1280 wide right before `VideoWriter.write()`** (`fps = source_fps / stride`). Boxes and zone polygons are both in source coordinates; resizing first would put them in a different space from the image and drop them off-frame. Compositing first cannot drift out of sync.
- Write parquet via `df.to_parquet(..., index=False)`.

**Check:** watch `annotated.mp4`. Boxes track people, IDs are mostly stable, zone outlines land where `zones_check.png` put them. Print row count, unique track count, wall-clock runtime.

---

## Phase 3 — Stride validation *(one-off experiment, no new code)*

Run Phase 2 twice on the reference clip: `stride: 1` and `stride: 3`. Compare unique track count and mean dwell — **with `min_track_seconds` applied to both**. Unfiltered, stride 1 gives the detector 3× more chances to spawn spurious short tracks and loses for a reason that has nothing to do with fragmentation. Mean dwell is the cleaner discriminator.

- Within ~10-15% → keep `stride: 3` as the default.
- Materially worse at stride 3 (more tracks, shorter mean dwell = ID fragmentation) → default becomes `stride: 1`, and `imgsz` becomes the speed knob instead.

Record both numbers in the spec's limitations section. Also note whether `bytetrack.yaml`'s frame-counted `track_buffer` needed lowering at stride 3 — at 5 fps the default buffer spans 3× more wall-clock than it was tuned for, which lets a stale track re-attach to a different person.

**Why now:** the stride decision changes the numbers every downstream metric reports. Settling it before writing analytics means never re-interpreting results.

---

## Phase 4 — `test_analyze.py`, written before `analyze.py`

Synthetic DataFrames only; no video, no model. Each test is a handful of hand-written rows.

| Test | Asserts |
|---|---|
| `test_dwell_from_time_not_rows` | frame_idx gaps of 3, dwell still correct — **the stride-bookkeeping canary** |
| `test_occupancy_max_within_second` | a mid-second spike shows in the bucket |
| `test_peak_equals_timeline_max` | headline peak == max of the timeline series |
| `test_staff_threshold_boundary` | exactly 0.5 fraction → staff (>= is inclusive) |
| `test_staff_min_seconds_guard` | a 0.5 s track fully inside staff_zone is *not* staff — and the guard is seconds, so it holds at any stride |
| `test_short_tracks_filtered_before_counting` | unique visitors excludes sub-`min_track_seconds` tracks |
| `test_zone_entry_reentry` | enter → leave → enter counts as 2 entries |
| `test_service_episode_overlap` | overlapping staff+customer intervals merge correctly |

**Check:** all fail, for the right reason (functions don't exist yet).

---

## Phase 5 — `analyze.py` (stages 2 + 3)

Pure functions taking a DataFrame, in the order the tests demand.

```python
load_tracks(path, cfg)      # reads parquet, drops tracks < min_track_seconds  ← the single filter point
classify_tracks(df, cfg)    # → {track_id: "staff"|"customer"}
occupancy_timeline(df)      # → per-second series, max within bucket
dwell_times(df)             # → per-track durations from video_time_s
zone_stats(df, zones, cfg)  # → entries + mean dwell per zone
service_episodes(df, cfg)   # → count + total seconds
```

Then reporting in the same file: `metrics.json`, the three charts, `summary.md`.

- Zone membership: precompute an `in_<zone>` boolean column per zone once at load, vectorised over `cv2.pointPolygonTest`. Every zone metric then reads columns rather than recomputing geometry.
- Anchor: `bottom_center` = `((x1+x2)/2, y2)`; `center` = `((x1+x2)/2, (y1+y2)/2)`. Config-selected.
- Charts: if `start_time` is set, x-axis is wall clock; otherwise relative seconds.
- `summary.md` leads with unique visitors / peak occupancy / mean dwell, and puts service episodes under an explicit "approximate" heading with the reason.

**Check:** `pytest` green. `metrics.json` numbers are sane against what you saw in `annotated.mp4` (if the video shows 2 staff and ~5 customers, the JSON should say roughly that).

---

## Phase 6 — `process.py` CLI and full run

```
python process.py <video-or-folder> [--draw-zones] [--analyze-only] [--frame-at N]
```

- Folder input → glob `*.mp4`, loop. ~3 lines.
- `--analyze-only` skips stage 1 and reads the existing parquet — this is the fast tuning loop, and the whole reason the pipeline is two-stage.
- Fail fast with "run --draw-zones first" if `zones` is missing or empty.

**Check:** delete `output/`, run clean end-to-end on the reference clip, confirm every artefact appears: `tracks.parquet`, `annotated.mp4`, `zones_check.png`, `metrics.json`, three charts, `summary.md`. Then run `--analyze-only` and confirm it completes in seconds.

---

## Sequencing rationale

Phases 0-1 are gates: unverified APIs and a mis-scaled polygon both poison everything after them, and both are cheap to check early. Phase 3 sits before the analytics because the stride decision changes what the numbers mean. Phase 4 precedes Phase 5 because the analytics are pure functions over synthetic data — the one part of this project where tests are genuinely cheaper than debugging.

## Deliberately skipped

Zone-drawing undo, multi-camera configs, OSD timestamp OCR, cross-video re-identification, progress bars. Add when the manual path actually hurts.

---

## Phase 0 results (2026-08-22) — GATE PASS

Verified by `verify_api.py` on the reference clip. Installed set frozen in `requirements.txt`
(ultralytics 8.4.126, supervision 0.30.0, torch 2.13.0, opencv-python 5.0.0.93, numpy 2.5.2, pandas 3.0.5).

| Assumption | Result |
|---|---|
| `YOLO("yolo11s.pt").track(persist=True, classes=[0])` yields `.id` | ✅ ids `[1, 2]` over the first 30 frames |
| Device selection | ✅ `mps` available |
| `sv.Detections.from_ultralytics(r).tracker_id` | ✅ populated `[1 2]` |
| Annotator names | ✅ `BoxAnnotator`, `LabelAnnotator`, `TraceAnnotator` all present as spec'd |
| Boxes in source coordinates | ✅ max box x = 1609.6 on a 2304-wide frame → source space. **Phase 2's annotate-then-resize order stands.** |
| `cv2.pointPolygonTest` | ✅ inside=True, outside=False |

Corrections to the spec:
- **`lap` must be installed explicitly.** `model.track()` imports it and ultralytics does not declare it; without it Phase 2 dies on the first tracked frame. Added to the dependency list.

Source clip confirmed: 2304×1296 @ 15.01 fps, 1829 frames (~122 s) — matches the spec.

`verify_api.py` is kept as the regeneratable gate rather than deleted; re-run it after any dependency bump.

---

## Phase 3 results (2026-08-22) — GATE PASS, `stride: 3` stays the default

Reference clip, `bytetrack.yaml` at defaults, `min_track_seconds: 1.0` applied to both runs.

| | `stride: 3` | `stride: 1` |
|---|---|---|
| Wall clock (mps) | 20 s | 56 s |
| Rows | 1075 | 3325 |
| Tracks, raw | 23 | 43 |
| Tracks, ≥ 1 s | 16 | 21 |
| Mean dwell | 14.8 s | 12.0 s |
| Median dwell | 6.4 s | 6.9 s |

**Decision: keep `stride: 3`.** The predicted failure mode — stride 3 fragmenting IDs, showing up as
more tracks and shorter dwell — did not appear. It went the other way: stride 1 produced 87% more
raw tracks and a *shorter* mean dwell, because 3× the detection opportunities means 3× the spurious
short tracks, and enough survive the 1 s filter to drag the mean down. Median dwell, the measure
least sensitive to that tail, agrees within 7%.

`track_buffer` was left at 30. Lowering it was the hedge against stale tracks re-attaching to a new
person at 5 fps; since stride 3 shows *fewer* tracks rather than more, there is no fragmentation to
correct. The residual risk is the opposite error — a wrong re-attachment merging two people into one
track — which this experiment cannot detect. The identity layer's non-overlap-in-time constraint
does not catch it either, because it operates on whole tracks.

Caveat: this is one 122 s clip with ~12 people. A busier scene, where boxes overlap more, could
still favour stride 1.
