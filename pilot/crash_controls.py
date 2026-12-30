"""Crash review on the 500 trafficqa_dev questions: vector search, no video, shuffled frames.

    .venv/bin/python <path>/pilot/crash_controls.py model [--limit N]    # ours_blank, ours_shuffled, base_blank (MLX)
    .venv/bin/python <path>/pilot/crash_controls.py vector [--limit N]   # SigLIP 2, no Qwen
    .venv/bin/python <path>/pilot/crash_controls.py report <ours rows> <base rows>   # stage 1 full-clip rows

Run from a checkout with ``video_train`` (``harness`` branch). Fixed before any score:
- blank: 16 mid-grey frames of the same size and times. The prompt is unchanged, so this measures guessing from words.
- shuffled: the same 16 frames in a random order (seeded per video), with the original times.
- vector: mean of the 16 normalised frame embeddings against "question option" text; the most similar option wins.
  "vector_option" (option text alone) is reported beside it. No cutoff or training.
Development data only.
"""
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import replace

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
COLS = ("ours", "base", "ours_shuffled", "ours_blank", "base_blank", "vector", "vector_option")


def key(r):
    return r["video_id"], str(r["qid"])


def dev(limit):
    from video_train import storage
    storage.require_root()
    by = defaultdict(list)
    for r in map(json.loads, open(storage.path("vdm", "manifests", "trafficqa_dev.jsonl"))):
        by[r["video_id"]].append(r)
    return list(by.items())[:limit]


def path(limit):
    from video_train import storage
    return storage.path("vdm", "pilot", "crash_controls_smoke.jsonl" if limit else "crash_controls.jsonl")


def done(p):
    return {(r["cond"], *key(r)) for r in map(json.loads, open(p))} if os.path.exists(p) else set()


def save(p, cond, r, pred):
    from video_train import storage
    with storage.drive_guard(), open(p, "a") as f:
        f.write(json.dumps({"cond": cond, "video_id": r["video_id"], "qid": r["qid"], "type": r["type"],
                            "pred": int(pred), "correct": int(pred) == r["answer_id"]}) + "\n")


def blank(v):
    from PIL import Image
    return replace(v, frames=[Image.new("RGB", f.size, (128, 128, 128)) for f in v.frames])


def shuffled(v, vid):
    fr = list(v.frames)
    random.Random(vid).shuffle(fr)
    return replace(v, frames=fr)


def model(limit):
    from run import ADAPTER
    from video_train import storage
    from video_train.adapters import adapter_scope, install_adapter
    from video_train.vdm_data import load_row_video
    from video_train.vdm_eval import Qwen
    p, vids = path(limit), dev(limit)
    have, awake, q = done(p), storage.keep_awake(), Qwen(192)

    def go(conds):
        for n, (vid, rs) in enumerate(vids):
            todo = [(c, [r for r in rs if (c, *key(r)) not in have]) for c in conds]
            if not any(x for _, x in todo):
                continue
            storage.check_alive()
            v = load_row_video(rs[0], 16)
            for c, x in todo:
                if x:
                    q.start(blank(v) if c.endswith("blank") else shuffled(v, vid), rs[0])
                    for r in x:
                        save(p, c, r, q.score(r)["pred"])
            print(conds, n + 1, "/", len(vids), flush=True)

    go(("base_blank",))  # before the adapter is installed
    print("adapter on", install_adapter(q.model, "video", storage.path("vdm", "checkpoints", ADAPTER)), "layers", flush=True)
    with adapter_scope("video"):
        go(("ours_shuffled", "ours_blank"))
    if awake:
        awake.terminate()


def vector(limit):
    from video_train.frame_select import SIGLIP, QuestionScorer
    from video_train.models import local_model
    from video_train.vdm_data import load_row_video
    p, vids = path(limit), dev(limit)
    have, m = done(p), QuestionScorer(local_model(SIGLIP))
    for n, (vid, rs) in enumerate(vids):
        x = [r for r in rs if ("vector_option", *key(r)) not in have]
        if not x:
            continue
        clip = m.image_embeddings(load_row_video(rs[0], 16).frames).mean(0)
        for r in x:
            for c, ts in (("vector", [f"{r['question']} {o}" for o in r["options"]]), ("vector_option", r["options"])):
                if (c, *key(r)) not in have:
                    save(p, c, r, (m.text_embeddings(ts) @ clip).argmax())
        print("vector", n + 1, "/", len(vids), flush=True)


def report(ours, base):
    from video_train import storage
    rows = defaultdict(dict)
    for c, f in (("ours", ours), ("base", base)):
        for r in map(json.loads, open(f)):
            rows[c][key(r)] = r
    for r in map(json.loads, open(storage.path("vdm", "pilot", "crash_controls.jsonl"))):
        rows[r["cond"]][key(r)] = r
    qs = [r for _, rs in dev(None) for r in rs]
    assert all(key(r) in rows[c] for c in COLS for r in qs), {c: len(rows[c]) for c in COLS}
    out = {"n": len(qs), "chance": float(np.mean([1 / len(r["options"]) for r in qs]))}
    for name, sub in (("all", qs), ("cause (A)", [r for r in qs if r["type"] == "A"])):
        vids = sorted({r["video_id"] for r in sub})
        at = {v: i for i, v in enumerate(vids)}
        n, hit = np.zeros(len(vids)), {c: np.zeros(len(vids)) for c in COLS}
        for r in sub:
            n[at[r["video_id"]]] += 1
            for c in COLS:
                hit[c][at[r["video_id"]]] += rows[c][key(r)]["correct"]
        pick = np.random.default_rng(0).integers(0, len(vids), (5000, len(vids)))
        d = n[pick].sum(1)
        o = {}
        for c in COLS:
            gap = (hit["ours"] - hit[c])[pick].sum(1) / d
            acc = hit[c][pick].sum(1) / d
            o[c] = {"acc": round(hit[c].sum() / n.sum(), 4), "range": np.percentile(acc, [2.5, 97.5]).round(4).tolist(),
                    "ours_minus": np.percentile(gap, [2.5, 50, 97.5]).round(4).tolist()}
        out[name] = {"questions": len(sub), "videos": len(vids), **o}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "report":
        report(a[2], a[3])
    else:
        {"model": model, "vector": vector}[a[1]](int(a[3]) if "--limit" in a else None)
