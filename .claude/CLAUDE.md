# YOLO Café Video Analytics

Batch CCTV analysis: person detection + tracking → per-zone occupancy, dwell, and staff/customer split.

- Spec: `docs/superpowers/specs/2026-08-22-yolo-video-analytics-design.md`
- Plan: `docs/superpowers/plans/2026-08-22-yolo-video-analytics-implementation.md` (6 gated phases, all complete, plus an identity stage the plan did not anticipate)

## Stack

Python 3.12 in `.venv`, managed by `uv`. Run everything as `uv run python ...` — never the system `python3` (3.14, no deps).

ultralytics 8.4 (YOLO11 + ByteTrack) · supervision 0.30 (annotators) · opencv · pandas + pyarrow · matplotlib · pytest. Pins in `requirements.txt`; regenerate with `uv pip freeze > requirements.txt`.

`lap` is required by `model.track()` but **not** declared by ultralytics. It must stay in `requirements.txt`.

After any dependency bump, re-run `uv run python verify_api.py` — it is the Phase 0 gate, not a test.

## Commands

```bash
uv run pytest                                     # 21 tests, the project's test surface
uv run python process.py <video> --draw-zones     # zone authoring (needs a display + a human)
uv run python process.py <video-or-folder>        # track + analyse
uv run python process.py <video> --analyze-only   # re-report from the parquet, ~1 s
uv run python process.py <video> --no-video       # skip annotated.mp4 on long recordings
uv run python verify_api.py <video>               # the Phase 0 dependency gate
```

## Layout

Four files, flat: `process.py` (CLI + `--draw-zones`), `track.py` (stage 1 → parquet + signatures), `analyze.py` (identity, roles, stages 2+3 → JSON/charts/md), `test_analyze.py`. Config in `config.yaml`. Results in `output/<video-stem>/`.

Reporting lives in `analyze.py`. The zone click-tool is a flag on `process.py`, not its own file. Don't add files.

**The order inside `analyze_video` is load-bearing: filter → classify → resolve identities.** A ghost track that reaches identity resolution can be merged into a real person and inflate their numbers. `test_ghost_track_cannot_join_a_person` pins it.

## Constraints

- **Durations come from `video_time_s`, never row counts.** Rows are strided (`stride: 3`); thresholds are in seconds so they hold at any stride. `frame_idx` is stored too, but only for provenance.
- **Ultralytics returns boxes in source coordinates** (verified: max x 1609.6 on a 2304-wide frame). Annotate the full-res frame, *then* resize the composited result to 1280 before writing. Resizing first puts boxes in a different space than the image.
- **Zone clicks are captured on a scaled preview — divide by `scale` before storing.** `zones_check.png` re-renders the saved polygons at full resolution; that image is the check.
- **Write the test first — it has paid off three times.** `test_adjacent_tracks_merge` and `test_seen_seconds_excludes_gaps` both failed on code that was already running and looked fine.
- Person class only (`classes=[0]`). Chairs are static and cups ID-swap under ByteTrack; those counts carried no information.
- Track filtering happens once, in `load_tracks()`. One filter point, so every metric counts the same population.
- Zones are `staff_zone`, `customer_side`, `passersby` — `entrance` was renamed; people there pass by, they do not enter.
- **`passersby` is where appearance dies.** The staircase is backlit by a hanging lamp, so everyone there is the same dark silhouette. Identity merging is gated to `staff` and `customer` roles for exactly this reason; masking overexposed pixels was tried and changed nothing. Passer-by counts are an upper bound.
- **Zone alone cannot classify.** The counter standing spot and the top step are ~40 px apart under this camera. `customer` needs zone + dwell + travel (`customer_max_travel`, normalised by box height so perspective does not fake stillness).
- **ByteTrack IDs are per-appearance, not per-person.** One staff member produced five track IDs on the reference clip. `resolve_identities()` merges them via colour signature plus a non-overlap-in-time constraint — two tracks alive at once are always two people. BoT-SORT+ReID was measured (14 tracks vs 16) and rejected: it patches flicker, it does not re-link a return.
- **`stride: 3` is validated, not assumed** (Phase 3): vs stride 1 it is 2.8× faster, yields 87% fewer raw tracks, and a *longer* mean dwell. Don't "improve" it to stride 1 without re-running that experiment.
- Reports never print `span_s` as dwell. `seen_s` sums a person's separate stretches; the span includes the gaps between them.
- No `tabulate`. `_md_table()` in `analyze.py` writes the one markdown table by hand.
- **Occupancy counts tracks, and that is correct.** The bucket maxes over frames, and two tracks of one person can never share a frame — `resolve_identities` refuses to merge tracks overlapping in time. Passing the identity mapping into `occupancy_timeline` was tried and was a no-op.
- `--no-video` skips `annotated.mp4` (~53 MB per 2 min; a full day would be ~12 GB). Metrics are unaffected.
- **`cap.read()` reports a mid-file decode failure exactly as it reports EOF.** Position vs `CAP_PROP_FRAME_COUNT` is the only way to tell them apart — without that check one glitch truncates a day-long recording silently. `MAX_CONSECUTIVE_BAD` must exceed the GOP length, since decoders only resync at a keyframe (measured: 65 frames on the reference codec).
- Device: `mps` if available, else `cpu`.

## Repo

Push to `origin` (`hutuleac/yolo-vlad`) at each phase checkpoint. Branch: `master`.

`.gitignore` keeps `*.mp4`, `*.pt`, `output/`, and `.venv/` out — the reference clip is 17 MB and weights are bigger. Don't commit binaries. History was rewritten once to purge a committed clip; keep it that way.

Commit messages carry no AI attribution — no `Co-Authored-By` trailers, no tool names.
