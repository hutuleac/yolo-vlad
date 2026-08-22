"""Phase 0 gate: prove the four calls the pipeline depends on actually work.
Run: uv run python verify_api.py <video.mp4>
"""
import sys
import cv2
import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO

video = sys.argv[1] if len(sys.argv) > 1 else "WhatsApp Video 2026-08-20 at 11.09.36.mp4"

# 2. device selection
dev = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {dev}")

# 3a. annotator names present in this supervision build
print("annotators:", [n for n in dir(sv) if "Annotator" in n])

model = YOLO("yolo11s.pt")
cap = cv2.VideoCapture(video)
print(f"source: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
      f"@ {cap.get(cv2.CAP_PROP_FPS):.2f}fps, {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames")

# 1. tracking over ~30 frames — ByteTrack needs several to confirm an id
ids_seen, frame, maxx = set(), None, 0.0
for _ in range(30):
    ok, frame = cap.read()
    if not ok:
        break
    r = model.track(frame, persist=True, classes=[0], device=dev, verbose=False)[0]
    if r.boxes is not None and r.boxes.id is not None:
        ids_seen.update(r.boxes.id.int().tolist())
    if r.boxes is not None and len(r.boxes):
        maxx = max(maxx, float(r.boxes.xyxy[:, 2].max()))
cap.release()
assert ids_seen, "no track ids after 30 frames"
print(f"track ids: {sorted(ids_seen)}")

# 3b. supervision bridge carries tracker_id
det = sv.Detections.from_ultralytics(r)
print(f"sv tracker_id: {det.tracker_id}")
assert det.tracker_id is not None, "from_ultralytics dropped tracker_id"

# 4. coordinate space: max box-x vs source width
print(f"max box x={maxx:.1f} vs source width={frame.shape[1]} -> "
      f"{'SOURCE coords' if maxx > frame.shape[1] * 0.55 else 'CHECK: may be inference coords'}")

# 5. polygon test
poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.int32)
inside = cv2.pointPolygonTest(poly, (50.0, 50.0), False) >= 0
outside = cv2.pointPolygonTest(poly, (500.0, 500.0), False) >= 0
print(f"pointPolygonTest inside={inside} outside={outside}")
assert inside and not outside
print("\nPHASE 0 GATE: PASS")
