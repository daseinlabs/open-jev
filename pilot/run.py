"""Pilot for the CTO demo: does our model lead the base model on crash, robot and hazard questions?

Run from a checkout that has ``video_train`` (the ``harness`` branch), Mac only:

    .venv/bin/python <path>/pilot/run.py fetch                 # download the 80 robot and hazard clips to the drive
    .venv/bin/python <path>/pilot/run.py run --limit 2         # smoke test, separate output
    .venv/bin/python <path>/pilot/run.py run                   # resumable
    .venv/bin/python <path>/pilot/run.py report

Conditions: base (no adapter, 16 frames), ours (16 frames), ours_mid and ours_last (one frame, repeated).
Fixed before any score: the questions, stageB_ep1 as our model, 16 frames, 192 tokens per 2 frames, and
the measure (accuracy averaged over the answer classes for robot, plain accuracy otherwise).
Development data only: trafficqa_dev, and robot / hazard clips to be left out of the final test.
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.request
from collections import defaultdict
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd())
ADAPTER = "stageB_ep1"
CONDS = ("base", "ours", "ours_mid", "ours_last")
SETS = ("crash", "robot", "hazard")
OUT = ("vdm", "pilot")


def load(name):
    from video_train import storage
    if name != "crash":
        rs = [json.loads(l) for l in open(os.path.join(HERE, f"{name}.jsonl"))]
        for r in rs:
            r["file"] = storage.path(*OUT, "clips", r["qid"] + ".mp4")
        return rs
    # cause (A) and could-it-have-been-avoided (I) questions, one per video, 20 of each
    dev = [json.loads(l) for l in open(storage.path("vdm", "manifests", "trafficqa_dev.jsonl"))]
    random.Random(0).shuffle(dev)
    out, seen, n = [], set(), defaultdict(int)
    for r in dev:
        if r["type"] in "AI" and n[r["type"]] < 20 and r["video_id"] not in seen:
            seen.add(r["video_id"])
            n[r["type"]] += 1
            out.append({**r, "qid": f"crash{len(out):02d}", "group": r["video_id"], "class": r["answer_id"],
                        "file": storage.path(r["video"])})
    return out


def fetch(_):
    from video_train import storage
    storage.require_root()
    os.makedirs(storage.path(*OUT, "clips"), exist_ok=True)
    for r in load("robot") + load("hazard"):
        if not os.path.exists(r["file"]):
            urllib.request.urlretrieve(r["url"], r["file"] + ".tmp")
            os.replace(r["file"] + ".tmp", r["file"])
    missing = [r["file"] for s in SETS for r in load(s) if not os.path.exists(r["file"])]
    print({s: len(load(s)) for s in SETS}, "missing:", missing)


def one_frame(v, i):
    return replace(v, frames=[v.frames[i]] * 2, timestamps=[v.timestamps[i]] * 2)


def run(args):
    from openjev.video import load_video
    from video_train import qwen3vl, storage
    storage.require_root()
    qwen3vl.LETTERS[:] = list("ABCDEFGHIJKLMNOP")  # hazard questions have 16 options
    from video_train.adapters import adapter_scope, install_adapter
    from video_train.vdm_eval import Qwen
    path = storage.path(*OUT, "smoke.jsonl" if args.limit else "rows.jsonl")
    done = {(r["cond"], r["qid"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    qs = [r for s in SETS for r in load(s)[:args.limit]]
    awake = storage.keep_awake()
    q = Qwen(192)

    def go(conds):
        for r in qs:
            todo = [c for c in conds if (c, r["qid"]) not in done]
            if not todo:
                continue
            storage.check_alive()
            v = load_video(r["file"], n_frames=16)
            for c in todo:
                t = time.perf_counter()
                q.start({"ours_mid": lambda: one_frame(v, 8), "ours_last": lambda: one_frame(v, 15)}.get(c, lambda: v)(), r)
                res = q.score(r)
                row = {"cond": c, "qid": r["qid"], "group": r["group"], "type": r["type"], "class": r["class"],
                       "answer_id": r["answer_id"], **res, "model_s": time.perf_counter() - t}
                with storage.drive_guard(), open(path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(c, r["qid"], "right" if res["correct"] else "wrong", f"{row['model_s']:.1f}s", flush=True)

    go(("base",))  # before the adapter is installed
    print("adapter on", install_adapter(q.model, "video", storage.path("vdm", "checkpoints", ADAPTER)), "layers", flush=True)
    with adapter_scope("video"):
        go(CONDS[1:])
    if awake:
        awake.terminate()


def accuracy(name, rs):
    if name != "robot":
        return float(np.mean([r["correct"] for r in rs]))
    by = defaultdict(list)
    for r in rs:
        by[r["class"]].append(r["correct"])
    return float(np.mean([np.mean(v) for v in by.values()]))


def summary(rows):
    """Per set: accuracy per condition, and ours minus each other condition with a 95% group-bootstrap interval."""
    out = {}
    for name in SETS:
        by = {c: {r["qid"]: r for r in rows if r["cond"] == c and r["qid"].startswith(name)} for c in CONDS}
        ids = sorted(set.intersection(*(set(v) for v in by.values())))
        if not ids:
            continue
        groups = defaultdict(list)
        for i in ids:
            groups[by["ours"][i]["group"]].append(i)
        keys, rng, diffs = sorted(groups), random.Random(0), defaultdict(list)
        for _ in range(2000):
            pick = [i for k in rng.choices(keys, k=len(keys)) for i in groups[k]]
            s = {c: accuracy(name, [by[c][i] for i in pick]) for c in CONDS}
            for c in CONDS:
                diffs[c].append(s["ours"] - s[c])
        acc = {c: accuracy(name, [by[c][i] for i in ids]) for c in CONDS}
        out[name] = {"n": len(ids), "groups": len(keys), "acc": acc,
                     "ours_minus": {c: [acc["ours"] - acc[c], *map(float, np.percentile(diffs[c], [2.5, 97.5]))]
                                    for c in CONDS if c != "ours"},
                     "model_s": float(np.mean([by["ours"][i]["model_s"] for i in ids]))}
    return out


def report(_):
    from video_train import storage
    rows = [json.loads(l) for l in open(storage.path(*OUT, "rows.jsonl"))]
    res = summary(rows)
    for name, s in res.items():
        print(f"\n{name}: {s['n']} questions, {s['groups']} videos, {s['model_s']:.1f} s per question")
        for c in CONDS:
            d = s["ours_minus"].get(c)
            print(f"  {c:10s} {s['acc'][c]:6.1%}" + (f"   ours ahead by {d[0]:+.1%} [{d[1]:+.1%}, {d[2]:+.1%}]" if d else ""))
    with open(storage.path(*OUT, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("fetch", "run", "report"))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    {"fetch": fetch, "run": run, "report": report}[a.cmd](a)
