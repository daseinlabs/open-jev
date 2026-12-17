"""PIPE: detection, tracking and still objects (docs/harness-plan.md §3).

    python -m harness.pipe index --clip <MEVA clip name>   # RT-DETRv2 + ByteTrack -> index/<clip>.json

Footage: <DATA_ROOT>/harness/footage/<clip>.r13.avi. Detection runs on every ``STEP``-th frame
(10 fps); persons and bags are tracked by separate ByteTrack instances. Times are seconds from the
clip start; boxes are [x1, y1, x2, y2] in source pixels.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from video_train import storage

DETECTOR = "PekingU/rtdetr_v2_r50vd"
FPS, STEP = 30, 3                       # source fps; detect every 3rd frame -> 10 fps
BATCH = 8
CONF = {"person": 0.5, "bag": 0.3}
BAG_CLASSES = ("backpack", "handbag", "suitcase")
STATIC_S = 90                           # playbook static_s
STILL_FRAC = 0.125                      # centre moves < 25% of the box size (checks use 2 * STILL_FRAC)
STILL_IN = 0.95                         # share of boxes that must stay within the still tolerance (stray duplicate boxes)
MERGE_GAP_S = 30                        # bag tracks at the same spot, gap below this -> one object
SAME_OBJ = 0.5                          # two bag tracks at the same time sharing this much of the smaller box are one object
ON_PERSON = 0.9                         # "bag" inside a person's box (above their feet) this share of its still time: worn, held or the person


def root(*p):
    return storage.path("harness", *p)


def footage(clip):
    return root("footage", f"{clip}.r13.avi")


def frames(path):
    """(t, RGB frame) for every STEP-th frame."""
    import cv2
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        if i % STEP:
            if not cap.grab():
                break
        else:
            ok, f = cap.read()
            if not ok:
                break
            yield i / FPS, cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()


def index(args):
    import supervision as sv
    import torch
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection
    storage.require_root()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = RTDetrImageProcessor.from_pretrained(DETECTOR)
    model = RTDetrV2ForObjectDetection.from_pretrained(DETECTOR).to(dev).eval()
    names = model.config.id2label
    kind = {i: ("person" if n == "person" else "bag") for i, n in names.items() if n == "person" or n in BAG_CLASSES}
    trackers = {k: sv.ByteTrack(frame_rate=FPS // STEP, lost_track_buffer=FPS // STEP * 3) for k in CONF}
    tracks, t_model, n = {}, 0.0, 0

    def run(batch):
        nonlocal t_model
        ts, ims = zip(*batch)
        h, w = ims[0].shape[:2]
        t0 = time.perf_counter()
        with torch.no_grad():
            x = proc(images=list(ims), return_tensors="pt").to(dev)
            res = proc.post_process_object_detection(model(**x), threshold=min(CONF.values()),
                                                     target_sizes=[(h, w)] * len(ims))
        t_model += time.perf_counter() - t0
        for t, r in zip(ts, res):
            lab = r["labels"].cpu().numpy()
            sc = r["scores"].cpu().numpy()
            bx = r["boxes"].cpu().numpy()
            for k, tr in trackers.items():
                m = np.array([kind.get(int(l)) == k and s >= CONF[k] for l, s in zip(lab, sc)], dtype=bool)
                det = sv.Detections(xyxy=bx[m].reshape(-1, 4), confidence=sc[m], class_id=lab[m].astype(int))
                det = tr.update_with_detections(det)
                for b, tid, s, c in zip(det.xyxy, det.tracker_id, det.confidence, det.class_id):
                    key = f"{k[0]}{int(tid)}"
                    tracks.setdefault(key, {"kind": k, "classes": {}, "boxes": []})
                    tracks[key]["boxes"].append([round(t, 2), *map(lambda v: round(float(v), 1), b), round(float(s), 3)])
                    cl = names[int(c)]
                    tracks[key]["classes"][cl] = tracks[key]["classes"].get(cl, 0) + 1

    t_all, batch = time.perf_counter(), []
    for item in frames(footage(args.clip)):
        batch.append(item)
        n += 1
        if len(batch) == BATCH:
            run(batch)
            batch = []
            if n % 400 == 0:
                print(f"{item[0]:.0f}s, {len(tracks)} tracks", flush=True)
    if batch:
        run(batch)
    out = {"clip": args.clip, "cam": args.clip.rsplit(".", 1)[1], "detector": DETECTOR, "fps": FPS / STEP,
           "frames": n, "model_s": round(t_model, 1), "wall_s": round(time.perf_counter() - t_all, 1),
           "tracks": tracks}
    os.makedirs(root("index"), exist_ok=True)
    with storage.drive_guard(), open(root("index", f"{args.clip}.json"), "w") as f:
        json.dump(out, f)
    c = {k: sum(v["kind"] == k for v in tracks.values()) for k in CONF}
    print(f"{args.clip}: {n} frames, tracks {c}, model {t_model:.0f}s (compute only), wall {out['wall_s']:.0f}s")


def load_index(clip):
    with storage.drive_guard():
        return json.load(open(root("index", f"{clip}.json")))


def _centre(b):
    return np.array([(b[1] + b[3]) / 2, (b[2] + b[4]) / 2])


def _inter(a, b):
    """Intersection area of boxes [x1, y1, x2, y2]."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a):
    return max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def static_objects(idx):
    """Bag tracks at the same spot merged into objects: [{tracks, boxes (time-sorted)}]."""
    bags = sorted((k for k, v in idx["tracks"].items() if v["kind"] == "bag"),
                  key=lambda k: idx["tracks"][k]["boxes"][0][0])
    objs = []
    for k in bags:
        bx = idx["tracks"][k]["boxes"]
        med = np.median(bx, axis=0)
        c, size, box = _centre(med), np.median([b[4] - b[2] for b in bx]), med[1:5]
        for o in objs:
            gap = bx[0][0] - o["boxes"][-1][0]
            same = (np.linalg.norm(c - o["centre"]) < STILL_FRAC * 2 * max(size, o["size"])
                    or (gap <= 0 and _inter(box, o["box"]) >= SAME_OBJ * min(_area(box), _area(o["box"]))))
            if gap <= MERGE_GAP_S and same:
                o["tracks"].append(k)
                o["boxes"] += bx
                break
        else:
            objs.append({"tracks": [k], "boxes": list(bx), "centre": c, "size": size, "box": box})
    for o in objs:
        o["boxes"].sort(key=lambda b: b[0])
    return objs


def on_person(idx, boxes):
    """Share of ``boxes`` ([t, x1, y1, x2, y2, ...]) that sit inside a person box, above that person's feet
    (most of the box inside it, its centre above 85% of their height): a bag worn or held, or part of the
    person the detector took for a bag. A bag on the floor beside someone sits at their feet."""
    pb = {}
    for v in idx["tracks"].values():
        if v["kind"] == "person":
            for b in v["boxes"]:
                pb.setdefault(round(b[0], 1), []).append(b[1:5])
    n = 0
    for b in boxes:
        box = b[1:5]
        cy = (box[1] + box[3]) / 2
        n += any(_inter(box, p) >= 0.6 * _area(box) and cy <= p[1] + 0.85 * (p[3] - p[1])
                 for p in pb.get(round(b[0], 1), []))
    return n / max(1, len(boxes))


def candidates(idx, dropped=None):
    """Still bag objects: [{id, tracks, box (median while still), still_from, last_seen}], one per spot: a later
    still object at a spot already taken in this clip is the same object, not a new case. Objects on a person
    (``on_person`` >= ON_PERSON) are not cases; they go to ``dropped`` if given."""
    out = []
    for o in static_objects(idx):
        bx = np.array(o["boxes"])
        if bx[-1, 0] - bx[0, 0] < STATIC_S:
            continue
        cs = np.stack([_centre(b) for b in bx])
        size = np.median(np.maximum(bx[:, 3] - bx[:, 1], bx[:, 4] - bx[:, 2]))
        for i in range(len(bx)):  # first time from which it stays put for STATIC_S
            j = np.searchsorted(bx[:, 0], bx[i, 0] + STATIC_S)
            if j < len(bx) and np.mean(np.linalg.norm(cs[i:j + 1] - cs[i], axis=1) < STILL_FRAC * size * 2) >= STILL_IN:
                box = np.median(bx[i:, 1:5], axis=0)
                c = {"id": o["tracks"][0], "tracks": o["tracks"], "box": [round(float(v), 1) for v in box],
                     "still_from": round(float(bx[i, 0]), 1), "last_seen": round(float(bx[-1, 0]), 1),
                     "on_person": round(on_person(idx, bx[i:].tolist()), 2)}
                if c["on_person"] >= ON_PERSON:
                    if dropped is not None:
                        dropped.append(c)
                elif not any(_inter(box, d["box"]) >= SAME_OBJ * min(_area(box), _area(d["box"])) for d in out):
                    out.append(c)
                break
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index").add_argument("--clip", required=True)
    args = p.parse_args()
    index(args)


if __name__ == "__main__":
    sys.exit(main())
