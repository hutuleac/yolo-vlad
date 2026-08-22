"""Stage 1: detect + track -> tracks.parquet (+ annotated.mp4)."""
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
import torch
from ultralytics import YOLO

OUT_WIDTH = 1280
MIN_SIG_HEIGHT = 80  # source px; smaller boxes carry too few pixels for a stable histogram
# A decoder only resyncs at the next keyframe, so the ceiling must exceed the GOP length:
# measured, a 200 KB corruption in the reference clip needs 65 skips before frames return.
# 150 is ~10 s at 15 fps. Too low and one glitch silently truncates the whole run.
MAX_CONSECUTIVE_BAD = 150  # source px; smaller boxes carry too few pixels for a stable histogram
ZONE_COLORS = [(0, 200, 255), (0, 255, 0), (255, 120, 0)]


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def signature(frame, box):
    """Colour signature of the upper body: HSV histogram, L1-normalised.

    Middle 60% of the width and the top half of the box — shoulders and torso, with the
    background and the floor cropped out. ponytail: clothing colour, not a ReID embedding;
    swap in OSNet here if two people in similar dark clothing get merged.
    """
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if h < MIN_SIG_HEIGHT:
        return None
    crop = frame[int(y1 + 0.05 * h):int(y1 + 0.55 * h), int(x1 + 0.2 * w):int(x2 - 0.2 * w)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist, norm_type=cv2.NORM_L1).flatten()


def track_video(video_path: Path, cfg: dict, out_dir: Path, write_video: bool = True) -> Path:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = cfg["stride"]

    model = YOLO(cfg["model"])
    dev = device()
    box, label, trace = sv.BoxAnnotator(), sv.LabelAnnotator(), sv.TraceAnnotator()
    zones = {n: np.array(p, np.int32) for n, p in (cfg.get("zones") or {}).items()}

    # ~53 MB per 2 minutes, so a full day would write ~12 GB. Optional for long recordings.
    out_size = (OUT_WIDTH, round(h * OUT_WIDTH / w))
    writer = (cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                              fps / stride, out_size) if write_video else None)

    rows, frame_idx, t0 = [], 0, time.time()
    sigs = {}  # track_id -> [summed histogram, n]
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    bad, skipped = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            # cap.read() reports a mid-file decode failure exactly as it reports EOF, so
            # position is the only way to tell them apart. Seek past the bad frame and
            # carry on; a long recording with one glitch must not truncate silently.
            if total and frame_idx < total - 1 and bad < MAX_CONSECUTIVE_BAD:
                bad += 1
                skipped += 1
                frame_idx += 1
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                continue
            break
        bad = 0
        if frame_idx % stride == 0:
            r = model.track(frame, persist=True, classes=[0], conf=cfg["conf"],
                            imgsz=cfg["imgsz"], device=dev, tracker="bytetrack.yaml",
                            verbose=False)[0]
            det = sv.Detections.from_ultralytics(r)
            # ByteTrack emits unconfirmed boxes with no id; tracker_id is None when none survive
            if det.tracker_id is None:
                det = sv.Detections.empty()
            else:
                det = det[det.tracker_id != None]  # noqa: E711
                t = frame_idx / fps
                for (x1, y1, x2, y2), tid, conf in zip(det.xyxy, det.tracker_id, det.confidence):
                    rows.append((frame_idx, t, int(tid), float(conf),
                                 float(x1), float(y1), float(x2), float(y2)))
                    s = signature(frame, (x1, y1, x2, y2))
                    if s is not None:
                        acc = sigs.setdefault(int(tid), [np.zeros_like(s), 0])
                        acc[0] += s
                        acc[1] += 1

            if writer is None:
                frame_idx += 1
                continue

            # annotate at source resolution, then resize — boxes are in source coordinates
            canvas = frame.copy()
            for i, (name, poly) in enumerate(zones.items()):
                c = ZONE_COLORS[i % len(ZONE_COLORS)]
                cv2.polylines(canvas, [poly], True, c, 3)
                cv2.putText(canvas, name, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 1.2, c, 3)
            if len(det):  # the annotators reject detections with no tracker_id field
                canvas = trace.annotate(canvas, det)
                canvas = box.annotate(canvas, det)
                canvas = label.annotate(canvas, det, labels=[f"#{i}" for i in det.tracker_id])
            writer.write(cv2.resize(canvas, out_size))
        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    df = pd.DataFrame(rows, columns=["frame_idx", "video_time_s", "track_id", "confidence",
                                     "x1", "y1", "x2", "y2"])
    path = out_dir / "tracks.parquet"
    df.to_parquet(path, index=False)
    pd.DataFrame({"track_id": list(sigs), "n": [n for _, n in sigs.values()],
                  "sig": [(s / n).tolist() for s, n in sigs.values()]}
                 ).to_parquet(out_dir / "signatures.parquet", index=False)
    print(f"{len(df)} rows, {df.track_id.nunique()} tracks, "
          f"{frame_idx} frames read @ stride {stride}, {time.time() - t0:.0f}s on {dev}"
          + (f" — WARNING: {skipped} unreadable frames skipped" if skipped else ""))
    return path
