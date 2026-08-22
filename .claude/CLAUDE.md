# YOLO Café Video Analytics

Batch CCTV analysis: person detection + tracking → per-zone occupancy, dwell, and staff/customer split.

- Spec: `docs/superpowers/specs/2026-08-22-yolo-video-analytics-design.md`
- Plan: `docs/superpowers/plans/2026-08-22-yolo-video-analytics-implementation.md` (6 gated phases; Phase 0 done)

## Stack

Python 3.12 in `.venv`, managed by `uv`. Run everything as `uv run python ...` — never the system `python3` (3.14, no deps).

ultralytics 8.4 (YOLO11 + ByteTrack) · supervision 0.30 (annotators) · opencv · pandas + pyarrow · matplotlib · pytest. Pins in `requirements.txt`; regenerate with `uv pip freeze > requirements.txt`.

`lap` is required by `model.track()` but **not** declared by ultralytics. It must stay in `requirements.txt`.

After any dependency bump, re-run `uv run python verify_api.py` — it is the Phase 0 gate, not a test.

## Layout

Four files, flat: `process.py` (CLI + `--draw-zones`), `track.py` (stage 1 → parquet), `analyze.py` (stages 2+3 → JSON/charts/md), `test_analyze.py`. Config in `config.yaml`. Results in `output/<video-stem>/`.

Reporting lives in `analyze.py`. The zone click-tool is a flag on `process.py`, not its own file. Don't add files.

## Constraints

- **Durations come from `video_time_s`, never row counts.** Rows are strided (`stride: 3`); thresholds are in seconds so they hold at any stride. `frame_idx` is stored too, but only for provenance.
- **Ultralytics returns boxes in source coordinates** (verified: max x 1609.6 on a 2304-wide frame). Annotate the full-res frame, *then* resize the composited result to 1280 before writing. Resizing first puts boxes in a different space than the image.
- **Zone clicks are captured on a scaled preview — divide by `scale` before storing.** `zones_check.png` re-renders the saved polygons at full resolution; that image is the check.
- Person class only (`classes=[0]`). Chairs are static and cups ID-swap under ByteTrack; those counts carried no information.
- Track filtering happens once, in `load_tracks()`. One filter point, so every metric counts the same population.
- `entrance` is the least reliable zone — people at the stairs are ~33 px at `imgsz: 1280`. Report it with that caveat.
- Device: `mps` if available, else `cpu`.

## Repo

Push to `origin` (`hutuleac/yolo-vlad`) at each phase checkpoint. Branch: `master`.

`.gitignore` keeps `*.mp4`, `*.pt`, `output/`, and `.venv/` out — the reference clip is 17 MB and weights are bigger. Don't commit binaries.
