"""YOLO café video analytics — CLI.

Phase 1: config + zone authoring (`--draw-zones`). Tracking and analysis land in later phases.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

CONFIG = Path(__file__).parent / "config.yaml"
ZONE_NAMES = ["staff_zone", "customer_side", "entrance"]
PREVIEW_WIDTH = 1280
COLORS = [(0, 200, 255), (0, 255, 0), (255, 120, 0)]


def load_config(path=CONFIG):
    return yaml.safe_load(path.read_text())


def output_dir(video: Path) -> Path:
    d = Path("output") / video.stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def grab_frame(video: Path, at_seconds: float):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(at_seconds * fps))
    ok, frame = cap.read()
    if not ok or frame is None:  # seek past the end, or a corrupt frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise SystemExit(f"cannot read a frame from {video}")
    return frame


def _draw(canvas, polys, current, scale):
    """Polygons are in source coordinates; canvas is the scaled preview."""
    for i, (name, pts) in enumerate(polys.items()):
        p = (np.array(pts, np.float32) * scale).astype(np.int32)
        cv2.polylines(canvas, [p], True, COLORS[i % len(COLORS)], 2)
        cv2.putText(canvas, name, tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    COLORS[i % len(COLORS)], 2)
    col = COLORS[len(polys) % len(COLORS)]
    for j, (x, y) in enumerate(current):
        pt = (int(x * scale), int(y * scale))
        cv2.circle(canvas, pt, 4, col, -1)
        if j:
            prev = current[j - 1]
            cv2.line(canvas, (int(prev[0] * scale), int(prev[1] * scale)), pt, col, 2)


def write_zones(zones: dict, path=CONFIG):
    """Rewrite the file from the `zones:` marker on — a full safe_dump would strip the comments."""
    head = path.read_text().split("\nzones:")[0]
    body = yaml.safe_dump({"zones": zones}, default_flow_style=None, sort_keys=False)
    path.write_text(head + "\n" + body)


def draw_zones(video: Path, at_seconds: float):
    frame = grab_frame(video, at_seconds)
    h, w = frame.shape[:2]
    scale = PREVIEW_WIDTH / w
    preview = cv2.resize(frame, (PREVIEW_WIDTH, round(h * scale)))

    polys, current = {}, []
    pending = list(ZONE_NAMES)

    def on_click(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x / scale, y / scale))  # store source coordinates, always

    win = "draw zones — click vertices | n: next zone | u: undo | q: save & quit"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_click)
    print(f"drawing: {pending[0]}")

    while True:
        canvas = preview.copy()
        _draw(canvas, polys, current, scale)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and current:
            current.pop()
        elif key == ord("n"):
            if len(current) < 3:
                print("need at least 3 points")
                continue
            polys[pending.pop(0)] = [[round(x), round(y)] for x, y in current]
            current = []
            if not pending:
                break
            print(f"drawing: {pending[0]}")
        elif key == ord("q"):
            if len(current) >= 3 and pending:
                polys[pending.pop(0)] = [[round(x), round(y)] for x, y in current]
            break
    cv2.destroyAllWindows()

    if not polys:
        raise SystemExit("no zones drawn — nothing written")
    write_zones(polys)
    print(f"wrote {len(polys)} zone(s) to {CONFIG}: {', '.join(polys)}")
    if pending:
        print(f"missing: {', '.join(pending)} — re-run --draw-zones to redo all three")

    check = frame.copy()  # the check renders at full resolution, not on the preview
    for i, (name, pts) in enumerate(polys.items()):
        p = np.array(pts, np.int32)
        cv2.polylines(check, [p], True, COLORS[i % len(COLORS)], 3)
        cv2.putText(check, name, tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    COLORS[i % len(COLORS)], 3)
    out = output_dir(video) / "zones_check.png"
    cv2.imwrite(str(out), check)
    print(f"check this image: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--draw-zones", action="store_true")
    ap.add_argument("--frame-at", type=float, default=45.0, help="seconds into the video")
    args = ap.parse_args()

    if args.draw_zones:
        draw_zones(args.video, args.frame_at)
    else:
        import track
        track.track_video(args.video, load_config(), output_dir(args.video))


if __name__ == "__main__":
    main()
