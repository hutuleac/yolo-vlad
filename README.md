# YOLO Café Video Analytics

Batch analysis of café CCTV footage. Point it at a video (or a folder of them) and it produces
people-counting metrics, per-zone occupancy and dwell times, a staff-vs-customer split, charts,
and a written summary — all computed locally, no footage leaves the machine.

> **Status: working end to end.** All six phases are complete on the reference clip — tracking,
> identity resolution, analytics, charts, and the written summary. See
> [Project status](#project-status).

---

## What it produces

For each video, in `output/<video-stem>/`:

| Artefact | What it is |
|---|---|
| `tracks.parquet` | One row per detected person per processed frame — the raw tracking output |
| `signatures.parquet` | One colour signature per track — the input to identity resolution |
| `annotated.mp4` | The clip with boxes, track IDs, movement trails, and zone outlines drawn on (skip with `--no-video`) |
| `zones_check.png` | Your zone polygons rendered on a full-resolution frame — the correctness check |
| `metrics.json` | Every scalar metric |
| `charts/occupancy.png` | Staff/customer count over time |
| `charts/dwell_hist.png` | Distribution of how long people stayed |
| `charts/zones.png` | Per-zone entry counts and mean dwell |
| `summary.md` | Headline numbers, longest-on-camera table, chart references, and stated caveats |

### The metrics

**Solid numbers** — report these with confidence:

- **Unique people**, split staff / customer / passer-by / walk-through, after identity resolution
  merges the tracks that belong to one person
- **Repeat visitors** — people whose appearances are separated by more than `return_gap_seconds`
- **Peak occupancy** and its timestamp
- **Occupancy timeline** — person count per second, max within each 1-second bucket
- **Dwell times** — per-person duration, plus a histogram and top dwellers
- **Per-zone analytics** — entry events and mean dwell inside each named zone
- **Longest on camera** — who to go back to the video for, with the number of tracker IDs each
  person was split across before identity resolution merged them

**Soft number** — flagged as approximate in the summary:

- **Service episodes** — stretches where a customer is at the counter while a staff member is behind it.
  It compounds the anchor choice, both zone polygons, *and* the staff heuristic, so it is the first
  number to distrust.

---

## How it works

Two stages, deliberately separate, writing intermediate files between them.

```
video ──▶ [ stage 1: track.py ] ──▶ tracks.parquet ─────▶ [ stages 2+3: analyze.py ] ──▶ metrics
             YOLO11 + ByteTrack     └▶ signatures.parquet ─┘   filter ─▶ classify ─▶ identity      charts
             (GPU-bound, 23 s)      └▶ annotated.mp4           pure functions over a DataFrame     summary
                                       (optional)             (no model, no video, 0.8 s)
```

**Why two stages** — measured on the reference clip: tracking takes 23 s, the analytics take 0.8 s.
Splitting them means you tune thresholds, redraw zones, and re-read the numbers without ever
re-running the model. That is what `--analyze-only` is for, and the whole reason the parquet exists.

**The order inside stage 2 is load-bearing** and enforced by `analyze_video`: filter → classify →
resolve identities. A sub-`min_track_seconds` ghost that reaches identity resolution can be merged
into a real person and inflate their numbers, so filtering happens exactly once, in `load_tracks`.

### Detection and tracking

**Person class only.** An earlier design tracked chairs and cups too; chairs are static and cups
ID-swap constantly under ByteTrack, so the resulting "count per class" was a metric with no
information in it.

Inference runs on every *N*th frame (`stride`, default 3 → 5 fps effective). Every row stores both
`frame_idx` and `video_time_s`. **All durations are computed from `video_time_s`, never from row
counts**, and every threshold is expressed in seconds — so changing the stride changes the runtime,
not the answers.

### Zones

Three polygons, drawn once by clicking on a sample frame: `staff_zone`, `customer_side`, `passersby`.
Each person's *anchor* point (box bottom-centre by default) is tested against them with
`cv2.pointPolygonTest`.

### Roles — zone, then dwell, then movement

Zone alone is not enough. Under a high oblique camera, the spot where a customer stands at the
counter and the top step of the staircase behind them are ~40 px apart — no polygon separates
those. So `classify_tracks` applies three conditions in order:

| Role | Rule |
|---|---|
| `staff` | ≥ `staff_threshold` of frames inside `staff_zone`, lasting ≥ `staff_min_seconds` |
| `passer_by` | majority of frames inside `passersby` |
| `customer` | majority inside `customer_side`, dwell ≥ `customer_min_seconds`, **and** anchor travels ≤ `customer_max_travel` body-heights |
| `walk_through` | in `customer_side` but failed one of the two customer conditions |

The travel test is what distinguishes standing from crossing. It is normalised by box height, so a
distant person is not scored as motionless merely for being small.

The duration guard on `staff` exists so a sub-second ghost detection behind the counter can never
be promoted to "a member of staff".

### Identity — merging the tracks that are one person

ByteTrack IDs are per-*appearance*, not per-person: step out of frame and you come back as a new
`track_id`. On the reference clip one staff member produced five IDs.

`resolve_identities` merges them back. Each track carries a colour signature — an HSV histogram of
the upper body, averaged over the track's frames — and tracks are matched to the closest known
person under two constraints:

1. **Appearance:** histogram-intersection distance below `identity_threshold`.
2. **Physics:** a person cannot overlap themselves in time. Two tracks alive at once are always two
   people, however alike they look. This rules out most bad merges for free.

Merging is applied only to `staff` and `customer` tracks. On the backlit staircase everyone is a
dark silhouette against a lamp, so every signature matches every other — attempting it there merged
a man with a bicycle into a girl in a yellow dress. Passers-by therefore each stay their own person,
which is also what a pass-by count wants.

`visits()` then splits each person's appearances into visits: a gap longer than
`return_gap_seconds` starts a new one. That is the repeat-customer signal.

This is clothing colour, not face recognition — it works *within* a recording, where people do not
change clothes. Across days it does not, and this camera sees almost no faces.

---

## Results on the reference clip

A 122 s clip of the counter, 2304×1296 at 15 fps. What a clean run produces, so you can tell
whether your own run is behaving:

```
1075 rows, 23 tracks, 1829 frames read @ stride 3, 23s on mps
12 people (9 passer_by, 1 staff, 1 customer, 1 walk_through) · peak 5 at 09:17:25 · 1 service episode
```

| | |
|---|---|
| Tracks after the 1 s filter | 16 |
| People after identity resolution | 12 |
| Staff | 1 person, split across 5 tracker IDs, 100.5 s on camera |
| Customer | 1 person, 49.8 s standing at the counter |
| Passers-by | 9, none merged — see the limitation below |
| Full run / re-analysis | 23 s / 0.8 s |

The staff row is the point of the identity layer: five tracker IDs, one person, and `seen_s` of
100.5 s rather than the 121.7 s span that would include the gaps between their appearances.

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

# Long recording? Skip the annotated video — it costs ~53 MB per 2 minutes
uv run python process.py all-day.mp4 --no-video

# Batch: every .mp4 in a folder
uv run python process.py footage/
```

### Drawing zones

`--draw-zones` opens a representative frame (`--frame-at 45` picks the second). Click vertices;
`u` undoes the last one; `n` closes the current polygon and moves to the next zone; `q` writes them
into `config.yaml` and exits. The three zone names are fixed and drawn in order, so the tool never
blocks on stdin — an `input()` prompt would freeze the OpenCV window on macOS.

Only the block from `zones:` onward is rewritten, so the comments above it survive.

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
customer_min_seconds: 5.0  # dwell in customer_side below this is a walk-through
customer_max_travel: 1.0   # ...and a customer stands: anchor moves <= this many body-heights
identity_threshold: 0.55   # colour-signature distance below which two tracks are one person
return_gap_seconds: 300    # a longer gap makes the next appearance a repeat visit

zones:
  staff_zone:    [[x, y], ...]
  customer_side: [[x, y], ...]
  passersby:     [[x, y], ...]
```

The two knobs worth turning first are `conf` (raise it if glass-door reflections produce phantom
people) and `min_track_seconds` (raise it if unique visitors looks inflated).

---

## Known limitations

State these alongside any number you hand to someone else:

- **ID switches under occlusion** split one person into several tracks. Identity resolution merges
  them back inside the shop; outside it does not. **Passer-by counts are an upper bound** — one
  person walking past twice counts twice.
- **The `passersby` zone is where appearance dies.** People on the staircase are backlit by a
  hanging lamp and reduce to dark silhouettes; colour signatures there are meaningless. Masking the
  overexposed pixels was tried and changed the grouping by exactly nothing.
- **Repeat-customer detection is same-recording only.** It matches clothing, and `return_gap_seconds`
  has not been validated against a recording long enough for anyone to actually return.
- **Reflections** in the glass fridge doors can produce spurious detections.
- **Corrupt frames are skipped, not fatal** — the run continues and reports how many were lost.
  Recovery waits for the decoder's next keyframe, so a single glitch costs a few seconds of
  footage rather than the rest of the file. If the count is large, distrust that stretch.
- **Service episodes are an approximation** and compound three separate sources of error.
- **Staff classification is positional**, not identity-based. Someone who leans over the counter for
  a while can be misclassified.
- **Everything right of the counter's floor edge is `staff_zone`** by design, including the far
  walkway. Anyone crossing there is counted as staff.
- **`return_gap_seconds` has never fired in practice.** The reference clip is 122 s, so nobody
  returns. Repeat-visitor detection is unit-tested but has no real-world evidence behind it yet.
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
| 1 | `config.yaml` + `--draw-zones` | ✅ Done — zones drawn and checked |
| 2 | `track.py` — stage 1 to parquet | ✅ Done — 1075 rows / 23 tracks / 43 s on `mps` |
| — | Identity resolution + role classification | ✅ Done — 16 tracks → 12 people, staff resolves to 1 |
| 3 | Stride 1 vs 3 validation experiment | ✅ Done — `stride: 3` confirmed, 2.8× faster, fewer spurious tracks |
| 4 | `test_analyze.py`, written first | ✅ Done — 18 tests, written before the code |
| 5 | `analyze.py` — analytics + report | ✅ Done |
| 6 | `process.py` CLI + clean end-to-end run | ✅ Done — 23 s to track, 0.8 s to re-analyse |

Measured on the reference clip: BoT-SORT with ReID was compared against ByteTrack and gave 14
tracks vs 16 — it patches flicker but cannot re-link someone who left and returned, so ByteTrack
plus the identity layer stayed.

- **Spec:** `docs/superpowers/specs/2026-08-22-yolo-video-analytics-design.md`
- **Plan:** `docs/superpowers/plans/2026-08-22-yolo-video-analytics-implementation.md`

### Deliberately not built

Multi-camera configs, OCR of the burned-in timestamp, cross-video or cross-day re-identification,
progress bars. Add them when the manual path actually hurts.

Identity resolution works *within* a recording. Across days it would need a real ReID model
(OSNet, CLIP embeddings) and would still struggle: this camera sees almost no faces, and clothing —
the only signal it does see — is exactly what changes overnight.

## Tests

```bash
uv run pytest
```

21 tests, all written before the code they check — and three of them caught real bugs in code that
was already running. `test_analyze.py` covers the analytics as pure functions over synthetic
DataFrames: no video, no model.

The ones worth knowing:

| Test | Why it exists |
|---|---|
| `test_dwell_from_time_not_rows` | Synthesises stride-3 gaps in `frame_idx` and asserts durations are still right. The canary for the entire stride-bookkeeping scheme. |
| `test_adjacent_tracks_merge` | One track ends at 10.0, its successor starts at 10.2 — the ID-switch shape. This failed when written: the overlap guard was refusing exactly the merges it existed to allow. |
| `test_seen_seconds_excludes_gaps` | A person seen 0-10 and 100-110 was on camera 20 s, not 110. Also failed when written. |
| `test_ghost_track_cannot_join_a_person` | Pins the filter-before-identity ordering. |
| `test_id_switch_within_a_second_does_not_inflate_occupancy` | Pins why occupancy counts tracks rather than resolved persons — and why passing the identity mapping through would be a no-op. |
| `test_travel_is_normalised_by_height` | The perspective guard: the same 30 px of movement means different things for a near and a far box. |

Stage 1 is verified visually via `annotated.mp4` and `zones_check.png` — model behaviour is not
cheaply assertable.

## Repository notes

Videos (`*.mp4`), model weights (`*.pt`), `output/`, and `.venv/` are git-ignored. Keep footage out
of the repo — it is large and, being CCTV of identifiable people, is not something to push to a
remote.
