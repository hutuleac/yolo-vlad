# YOLO Café Video Analytics

Batch analysis of café CCTV footage. Point it at a video (or a folder of them) and it produces
people-counting metrics, per-zone occupancy and dwell times, a staff-vs-customer split, charts,
and a written summary — all computed locally, no footage leaves the machine.

> **Status: under construction.** Phase 0 (environment + API verification) is complete and green.
> The pipeline itself (`process.py`, `track.py`, `analyze.py`) is not written yet. See
> [Project status](#project-status) for exactly what runs today.

---

## What it produces

For each video, in `output/<video-stem>/`:

| Artefact | What it is |
|---|---|
| `tracks.parquet` | One row per detected person per processed frame — the raw tracking output |
| `annotated.mp4` | The clip with boxes, track IDs, movement trails, and zone outlines drawn on |
| `zones_check.png` | Your zone polygons rendered on a full-resolution frame — the correctness check |
| `metrics.json` | Every scalar metric |
| `charts/occupancy.png` | Staff/customer count over time |
| `charts/dwell_hist.png` | Distribution of how long people stayed |
| `charts/zones.png` | Per-zone entry counts and mean dwell |
| `summary.md` | Headline numbers, chart references, and stated caveats |

### The metrics

**Solid numbers** — report these with confidence:

- **Unique visitors**, split staff vs customer (treat as an *upper bound*; ID switches inflate it)
- **Peak occupancy** and its timestamp
- **Occupancy timeline** — person count per second, max within each 1-second bucket
- **Dwell times** — per-person duration, plus a histogram and top dwellers
- **Per-zone analytics** — entry events and mean dwell inside each named zone

**Soft number** — flagged as approximate in the summary:

- **Service episodes** — stretches where a customer is at the counter while a staff member is behind it.
  It compounds the anchor choice, both zone polygons, *and* the staff heuristic, so it is the first
  number to distrust.

---

## How it works

Two stages, deliberately separate, writing an intermediate file between them.

```
video ──▶ [ stage 1: track.py ] ──▶ tracks.parquet ──▶ [ stage 2+3: analyze.py ] ──▶ metrics + charts + summary
             YOLO11 + ByteTrack           │                  pure functions over a DataFrame
             (slow, GPU-bound)            │                  (fast, no model, no video)
                                          └── annotated.mp4
```

**Why two stages:** tracking a 2-minute clip takes minutes; the analytics take seconds. Splitting them
means you tune thresholds, redraw zones, and re-read the numbers without ever re-running the model —
that is what `--analyze-only` is for, and it is the whole reason the parquet file exists.

### Detection and tracking

**Person class only.** An earlier design tracked chairs and cups too; chairs are static and cups
ID-swap constantly under ByteTrack, so the resulting "count per class" was a metric with no
information in it.

Inference runs on every *N*th frame (`stride`, default 3 → 5 fps effective). Every row stores both
`frame_idx` and `video_time_s`. **All durations are computed from `video_time_s`, never from row
counts**, and every threshold is expressed in seconds — so changing the stride changes the runtime,
not the answers.

### Zones

Three polygons, drawn once by clicking on a sample frame: `staff_zone`, `customer_side`, `entrance`.
Each person's *anchor* point (box bottom-centre by default) is tested against them with
`cv2.pointPolygonTest`.

**Staff classification is a heuristic, not recognition:** a track is staff if at least
`staff_threshold` (default 0.5) of its frames put its anchor inside `staff_zone` *and* it lasts at
least `staff_min_seconds`. The duration guard exists so a sub-second ghost detection behind the
counter can never be promoted to "a member of staff".

---

## Setup

Requires [`uv`](https://docs.astral.sh/uv/) and macOS or Linux.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

Model weights (`yolo11s.pt`, ~20 MB) download automatically on first run and are git-ignored.

Verify the environment before doing anything else:

```bash
uv run python verify_api.py path/to/video.mp4
```

This is a **gate, not a test**. It proves tracking returns populated IDs, the GPU device resolves,
the supervision annotators exist under the names the code uses, boxes come back in source
coordinates, and polygon testing works. Re-run it after any dependency bump.

> Always invoke Python as `uv run python ...`. The system `python3` is a different interpreter with
> none of these packages.

---

## Usage

```bash
# 1. Draw the zones (once per camera angle) — opens a window, click the polygons
uv run python process.py video.mp4 --draw-zones

# 2. Full run: track, then analyse
uv run python process.py video.mp4

# 3. Re-analyse without re-running the model — the fast tuning loop
uv run python process.py video.mp4 --analyze-only

# Batch: every .mp4 in a folder
uv run python process.py footage/
```

### Drawing zones

`--draw-zones` opens a representative frame (`--frame-at 45` picks the second). Click vertices;
`n` closes the current polygon and prompts for the next zone name; `q` writes them into
`config.yaml` and exits.

**Then open `output/<stem>/zones_check.png` and actually look at it.** Every zone metric in the
project inherits this file, and a mis-drawn polygon produces confident, wrong numbers rather than
an error.

One rule that is not obvious: **`staff_zone` must cover the counter *surface* and its front edge**,
not just the floor behind it. The camera is high and oblique, so staff are occluded from the waist
down and their box bottom lands on the counter edge, not the floor.

### Configuration — `config.yaml`

```yaml
model: yolo11s.pt
imgsz: 1280            # inference size; source is 2304x1296
conf: 0.30
stride: 3              # process every Nth frame → 5 fps effective
anchor: bottom_center  # bottom_center | center — the point tested against zone polygons
start_time: "2026-08-20 09:17"   # wall clock at video t=0, read off the burned-in OSD
                                 # optional; charts fall back to relative seconds
min_track_seconds: 1.0  # drop shorter tracks as detector noise / reflections
staff_threshold: 0.5    # track is staff if >= this fraction of frames fall in staff_zone
staff_min_seconds: 1.5  # ...and it lasts at least this long

zones:
  staff_zone:    [[x, y], ...]
  customer_side: [[x, y], ...]
  entrance:      [[x, y], ...]
```

The two knobs worth turning first are `conf` (raise it if glass-door reflections produce phantom
people) and `min_track_seconds` (raise it if unique visitors looks inflated).

---

## Known limitations

State these alongside any number you hand to someone else:

- **ID switches under occlusion** split one person into several tracks. `min_track_seconds` removes
  the fragments too short to matter; the rest inflate the count. **Unique visitors is an upper bound.**
- **`entrance` is the least reliable zone.** People at the top of the stairs are ~60 px tall in
  source and ~33 px at `imgsz: 1280` — near the detector's floor. Check that region specifically when
  watching `annotated.mp4`.
- **Reflections** in the glass fridge doors can produce spurious detections.
- **Service episodes are an approximation** and compound three separate sources of error.
- **Staff classification is positional**, not identity-based. Someone who leans over the counter for
  a while can be misclassified; someone who is inherently the same person across an ID switch is
  classified twice.
- All times are relative to video start unless `start_time` is set.

## Design decisions worth knowing

- **Local inference, not a hosted API.** The product here is *tracking* — persistent IDs across
  frames — and that state lives on your machine regardless. A detection API would move the cheapest
  part off-box while adding latency, per-frame cost, and an upload of identifiable CCTV footage.
- **`cv2.pointPolygonTest` over `supervision.PolygonZone`.** That constructor has churned across
  releases; `cv2` arrives with ultralytics anyway. Zero version coupling on the one geometric test
  that matters.
- **Track filtering happens once**, at load, so every metric counts the same population.
- **Annotate at full resolution, then resize.** Ultralytics returns boxes in *source* coordinates
  (verified in Phase 0). Resizing the frame first would draw boxes in a different space than the
  image.
- **`lap` is pinned explicitly.** `model.track()` imports it, but ultralytics does not declare it as
  a dependency — without it, tracking dies on the first frame.

---

## Project status

Built in gated phases; each one ends with a check that must pass before the next begins.

| Phase | What | State |
|---|---|---|
| 0 | Environment + API verification | ✅ Done — `verify_api.py` passes |
| 1 | `config.yaml` + `--draw-zones` | ⬜ Next — needs a human at the keyboard |
| 2 | `track.py` — stage 1 to parquet | ⬜ |
| 3 | Stride 1 vs 3 validation experiment | ⬜ |
| 4 | `test_analyze.py`, written first | ⬜ |
| 5 | `analyze.py` — analytics + report | ⬜ |
| 6 | `process.py` CLI + clean end-to-end run | ⬜ |

- **Spec:** `docs/superpowers/specs/2026-08-22-yolo-video-analytics-design.md`
- **Plan:** `docs/superpowers/plans/2026-08-22-yolo-video-analytics-implementation.md`

### Deliberately not built

Zone-drawing undo, multi-camera configs, OCR of the burned-in timestamp, cross-video
re-identification, progress bars. Add them when the manual path actually hurts.

## Tests

```bash
uv run pytest
```

`test_analyze.py` covers the analytics as pure functions over synthetic DataFrames — no video, no
model. The load-bearing one is `test_dwell_from_time_not_rows`: it synthesises stride-3 gaps in
`frame_idx` and asserts durations are still correct. That test is the canary for the entire
stride-bookkeeping scheme.

Stage 1 is verified visually via `annotated.mp4` and `zones_check.png` — model behaviour is not
cheaply assertable.

## Repository notes

Videos (`*.mp4`), model weights (`*.pt`), `output/`, and `.venv/` are git-ignored. Keep footage out
of the repo — it is large and, being CCTV of identifiable people, is not something to push to a
remote.
