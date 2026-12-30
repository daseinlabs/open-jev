"""Final crash test, scored ONCE on the 1,000 reserved trafficqa_test questions. Start only on the owner's go-ahead.

    .venv/bin/python <path>/pilot/crash_test.py check              # counts and missing files only, no scores
    .venv/bin/python <path>/pilot/crash_test.py model | vector     # resumable
    .venv/bin/python <path>/pilot/crash_test.py report

Fixed before scoring: stageB_ep1, 16 frames, 192 tokens per 2 frames, methods as in crash_controls.py.
Main result: ours minus base on all questions, 95% range grouped by video. A win needs at least 10 points over the
best opponent (base, vector, vector_option), a range above zero, and a one-frame drop whose range is above zero.
Also reported whatever it shows: ours_blank, and cause questions alone. Event order is not claimed (dev: no effect).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.getcwd()]
import crash_controls as cc

COLS = ("ours", "base", "ours_mid", "ours_blank", "vector", "vector_option")


def dev_to_test():
    from video_train import storage

    def test(limit):
        storage.require_root()
        by = {}
        for r in map(json.loads, open(storage.path("vdm", "manifests", "trafficqa_test.jsonl"))):
            by.setdefault(r["video_id"], []).append(r)
        return list(by.items())
    cc.dev, cc.path, cc.COLS = test, lambda limit: storage.path("vdm", "pilot", "crash_test.jsonl"), COLS


def check():
    from video_train import storage
    vids = cc.dev(None)
    print({"videos": len(vids), "questions": sum(len(r) for _, r in vids),
           "missing": sum(not os.path.exists(storage.path(r[0]["video"])) for _, r in vids)})


def model():
    from run import ADAPTER, one_frame
    from video_train import storage
    from video_train.adapters import adapter_scope, install_adapter
    from video_train.vdm_data import load_row_video
    from video_train.vdm_eval import Qwen
    p, vids = cc.path(None), cc.dev(None)
    have, awake, q = cc.done(p), storage.keep_awake(), Qwen(192)
    view = {"ours_mid": lambda v: one_frame(v, 8), "ours_blank": cc.blank}

    def go(conds):
        for n, (_, rs) in enumerate(vids):
            todo = [(c, [r for r in rs if (c, *cc.key(r)) not in have]) for c in conds]
            if not any(x for _, x in todo):
                continue
            storage.check_alive()
            v = load_row_video(rs[0], 16)
            for c, x in todo:
                if x:
                    q.start(view.get(c, lambda v: v)(v), rs[0])
                    for r in x:
                        cc.save(p, c, r, q.score(r)["pred"])
            print(conds, n + 1, "/", len(vids), flush=True)  # progress only, no running score

    go(("base",))  # before the adapter is installed
    print("adapter on", install_adapter(q.model, "video", storage.path("vdm", "checkpoints", ADAPTER)), "layers", flush=True)
    with adapter_scope("video"):
        go(("ours", "ours_mid", "ours_blank"))
    if awake:
        awake.terminate()


if __name__ == "__main__":
    dev_to_test()
    {"check": check, "model": model, "vector": lambda: cc.vector(None), "report": lambda: cc.report()}[sys.argv[1]]()
