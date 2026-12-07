"""Draw the target's box on a clip: the one renderer for Stage C data and the harness `watch`.

The model is asked about "the boxed person / object", so training and inference must draw the
box the same way: a red rectangle (3 px at output size) on every output frame, from the tracker's
boxes, interpolated between known frames and held at the ends.

Views (playbook `view`):
- ``target``: a crop around the target, 3x the size of its largest box, at least 336 px high,
  4:3, clamped to the frame. A 40 px person keeps enough vision tokens.
- ``scene``: the whole frame.
Output: H.264 mp4, at most 640x480 (target) or 854x480 (scene), ``fps`` frames per second.
"""
from __future__ import annotations

import bisect
import subprocess

import numpy as np

RED = (0, 0, 255)  # BGR
THICK = 3


def interp(boxes: dict[int, tuple], f: int):
    """Box at frame ``f``: linear between the nearest known frames, held before / after them."""
    ks = sorted(boxes)
    i = bisect.bisect_left(ks, f)
    if i < len(ks) and ks[i] == f:
        return boxes[f]
    if i == 0:
        return boxes[ks[0]]
    if i == len(ks):
        return boxes[ks[-1]]
    a, b = ks[i - 1], ks[i]
    w = (f - a) / (b - a)
    return tuple((1 - w) * p + w * q for p, q in zip(boxes[a], boxes[b]))


def crop_region(boxes, fw, fh, view):
    if view == "scene":
        return 0, 0, fw, fh
    bs = np.array(list(boxes.values()), float)
    cx, cy = (bs[:, 0].min() + bs[:, 2].max()) / 2, (bs[:, 1].min() + bs[:, 3].max()) / 2
    h = max(3 * (bs[:, 3] - bs[:, 1]).max(), 3 * (bs[:, 2] - bs[:, 0]).max() * 3 / 4, 336)
    w = h * 4 / 3
    w, h = min(w, fw), min(h, fh)
    x0 = int(np.clip(cx - w / 2, 0, fw - w))
    y0 = int(np.clip(cy - h / 2, 0, fh - h))
    return x0, y0, x0 + int(w), y0 + int(h)


def _writer(out, w, h, fps):
    return subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)


def _even(x):
    return max(2, int(x) // 2 * 2)


def render(src: str, f0: int, f1: int, boxes: dict[int, tuple], out: str, view: str = "target",
           step: int = 3, fps: int = 10) -> dict:
    """Frames ``f0..f1`` (every ``step``-th) of ``src`` with the target box; returns render info."""
    import cv2
    cap = cv2.VideoCapture(src)
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, y0, x1, y1 = crop_region(boxes, fw, fh, view)
    max_w, max_h = (640, 480) if view == "target" else (854, 480)
    s = min(max_w / (x1 - x0), max_h / (y1 - y0), 1.0 if view == "scene" else 4.0)
    ow, oh = _even((x1 - x0) * s), _even((y1 - y0) * s)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    proc, n, f = _writer(out, ow, oh, fps), 0, f0
    try:
        while f <= f1:
            ok, img = cap.read()
            if not ok:
                break
            if (f - f0) % step == 0:
                im = cv2.resize(img[y0:y1, x0:x1], (ow, oh), interpolation=cv2.INTER_AREA)
                bx = interp(boxes, f)
                p = [int((bx[0] - x0) * ow / (x1 - x0)), int((bx[1] - y0) * oh / (y1 - y0)),
                     int((bx[2] - x0) * ow / (x1 - x0)), int((bx[3] - y0) * oh / (y1 - y0))]
                cv2.rectangle(im, (p[0], p[1]), (p[2], p[3]), RED, THICK)
                proc.stdin.write(im.tobytes())
                n += 1
            f += 1
    finally:
        proc.stdin.close()
        proc.wait()
        cap.release()
    if proc.returncode or n == 0:
        raise RuntimeError(f"render failed: {src} frames {f0}-{f1} ({n} written)")
    box_h = float(np.mean([b[3] - b[1] for b in boxes.values()]))
    return {"frames": n, "crop": [x0, y0, x1, y1], "size": [ow, oh], "box_h": box_h}


def render_image(src: str, out: str, seconds: float = 2.0, fps: int = 4) -> dict:
    """A still crop of one person as a short clip, boxed at its border (attribute sets)."""
    import cv2
    img = cv2.imread(src)
    if img is None:
        raise RuntimeError(f"cannot read {src}")
    h, w = img.shape[:2]
    s = min(640 / w, 336 / h)  # same scale class as a target crop (336 px high)
    ow, oh = _even(w * s), _even(h * s)
    im = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (1, 1), (ow - 2, oh - 2), RED, THICK)
    proc = _writer(out, ow, oh, fps)
    for _ in range(int(seconds * fps)):
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    proc.wait()
    if proc.returncode:
        raise RuntimeError(f"render failed: {src}")
    return {"frames": int(seconds * fps), "size": [ow, oh], "box_h": float(h)}
