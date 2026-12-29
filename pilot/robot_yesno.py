"""Follow-up: did the robot succeed? Yes or no, on real clips the pilot did not use.

    python pilot/robot_yesno.py build <RoboFAC qa dir> <RoboFAC file list json>   # once, writes robot_yesno.jsonl
    .venv/bin/python <path>/robot_yesno.py fetch | run [--limit N] | report       # Mac, next to run.py

Why: in the pilot P(succeeds) ranked successes above failures well (AUC 0.93, chosen after seeing scores), although
the top answer was nearly always "succeeds". Fixed before scoring: the 40 pilot clips ("fit") set each condition's
cutoff (best balanced accuracy); 96 new attempts ("test"), 8 successes and 8 failures for each of 6 tasks, are scored
with that cutoff. AUC needs no cutoff. Every attempt used here must be left out of the final test.
"""
import collections
import glob
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.getcwd()]
FILE = os.path.join(HERE, "robot_yesno.jsonl")
CONDS = ("base", "ours", "ours_mid", "ours_last")
HF = "https://huggingface.co/datasets/MINT-SJTU/RoboFAC-dataset/resolve/main/realworld_data/"


def key(video):
    return video.replace("observation.images.above/", "")


def build(src, listing):
    exists = {x["path"] for x in json.load(open(listing))}
    pilot = {r["group"]: r for r in map(json.loads, open(os.path.join(HERE, "robot.jsonl")))}
    by, info = collections.defaultdict(list), {}
    for f in sorted(glob.glob(os.path.join(src, "*realworld*.json"))):
        for v in json.load(open(f)).values():
            if "observation.images.above" in v["video"] and f"realworld_data/{v['video']}" in exists:
                ok = "Failure identification" not in v["annos"]
                info[key(v["video"])] = (v["video"], v["task"], v["annos"]["Task identification"][1]["value"], ok)
    for g, (_, task, _, ok) in sorted(info.items()):
        if g not in pilot:
            by[(task, ok)].append(g)
    rng = random.Random(1)
    picks = [("fit", g) for g in sorted(pilot)]
    for k in sorted(by):
        picks += [("test", g) for g in rng.sample(by[k], 8)]
    with open(FILE, "w") as f:
        for i, (part, g) in enumerate(picks):
            video, task, text, ok = info[g]
            options = ["Yes, it succeeds.", "No, it fails."]
            if rng.random() < 0.5:
                options.reverse()
            yes = options.index("Yes, it succeeds.")
            f.write(json.dumps({"source": "robofac", "part": part, "qid": f"yn{i:03d}", "group": g, "type": task, "success": ok,
                                "question": f'The robot arm was told: "{text}" Does it succeed?', "options": options,
                                "yes": yes, "answer_id": yes if ok else 1 - yes, "url": HF + video}) + "\n")
    print(collections.Counter((p, info[g][3]) for p, g in picks))


def load():
    from video_train import storage
    return [{**r, "file": storage.path("vdm", "pilot", "clips", r["qid"] + ".mp4")} for r in map(json.loads, open(FILE))]


def fetch():
    import urllib.request
    for r in load():
        if not os.path.exists(r["file"]):
            urllib.request.urlretrieve(r["url"], r["file"] + ".tmp")
            os.replace(r["file"] + ".tmp", r["file"])
    print("clips ready:", sum(os.path.exists(r["file"]) for r in load()))


def run(limit):
    from openjev.video import load_video
    from run import ADAPTER, one_frame
    from video_train import storage
    from video_train.adapters import adapter_scope, install_adapter
    from video_train.vdm_eval import Qwen
    storage.require_root()
    path = storage.path("vdm", "pilot", "robot_yesno_smoke.jsonl" if limit else "robot_yesno_rows.jsonl")
    done = {(r["cond"], r["qid"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    awake, q = storage.keep_awake(), Qwen(192)

    def go(conds):
        for r in load()[:limit]:
            todo = [c for c in conds if (c, r["qid"]) not in done]
            if not todo:
                continue
            storage.check_alive()
            v = load_video(r["file"], n_frames=16)
            for c in todo:
                q.start(one_frame(v, 8) if c == "ours_mid" else one_frame(v, 15) if c == "ours_last" else v, r)
                res = q.score(r)
                row = {"cond": c, "qid": r["qid"], "part": r["part"], "type": r["type"], "success": r["success"],
                       "p_yes": res["probs"][r["yes"]]}
                with storage.drive_guard(), open(path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(c, r["qid"], r["success"], f"{row['p_yes']:.3f}", flush=True)

    go(("base",))  # before the adapter is installed
    print("adapter on", install_adapter(q.model, "video", storage.path("vdm", "checkpoints", ADAPTER)), "layers", flush=True)
    with adapter_scope("video"):
        go(CONDS[1:])
    if awake:
        awake.terminate()


def auc(p, y):
    a, b = p[y][:, None], p[~y][None]
    return float(((a > b) + 0.5 * (a == b)).mean())


def balanced(p, y, t):
    return float(((p[y] >= t).mean() + (p[~y] < t).mean()) / 2)


def cutoff(p, y):
    s = np.unique(p)
    ts = np.concatenate([[0.0], (s[1:] + s[:-1]) / 2, [1.01]])
    return float(max(ts, key=lambda t: balanced(p, y, t)))


def summary(rows):
    """Test-part AUC and balanced accuracy (at 0.5 and at the fitted cutoff), and ours minus each other condition."""
    P, Y = {}, {}
    for c in CONDS:
        for part in ("fit", "test"):
            rs = sorted((r for r in rows if r["cond"] == c and r["part"] == part), key=lambda r: r["qid"])
            P[c, part], Y[part] = np.array([r["p_yes"] for r in rs]), np.array([r["success"] for r in rs], bool)
    y, cut = Y["test"], {c: cutoff(P[c, "fit"], Y["fit"]) for c in CONDS}
    rng, boot = np.random.default_rng(0), collections.defaultdict(list)
    yes, no = np.flatnonzero(y), np.flatnonzero(~y)
    for _ in range(2000):
        i = np.concatenate([rng.choice(yes, len(yes)), rng.choice(no, len(no))])
        for c in CONDS:
            boot[c, "auc"].append(auc(P[c, "test"][i], y[i]))
            boot[c, "acc"].append(balanced(P[c, "test"][i], y[i], cut[c]))
    out = {}
    for c in CONDS:
        p = P[c, "test"]
        out[c] = {"n": len(y), "auc": auc(p, y), "acc_at_0.5": balanced(p, y, 0.5), "cutoff": cut[c],
                  "acc": balanced(p, y, cut[c]), "successes_found": float((p[y] >= cut[c]).mean()),
                  "failures_caught": float((p[~y] < cut[c]).mean())}
        for m in ("auc", "acc"):
            b = np.array(boot[c, m])
            out[c][m + "_range"] = np.percentile(b, [2.5, 97.5]).round(3).tolist()
            if c != "ours":
                out[c]["ours_minus_" + m] = np.percentile(np.array(boot["ours", m]) - b, [2.5, 50, 97.5]).round(3).tolist()
    return out


def report():
    from video_train import storage
    rows = [json.loads(l) for l in open(storage.path("vdm", "pilot", "robot_yesno_rows.jsonl"))]
    print(json.dumps(summary(rows), indent=1))
    for t in sorted({r["type"] for r in rows}):
        rs = [r for r in rows if r["type"] == t and r["part"] == "test"]
        print(t, {c: round(auc(np.array([r["p_yes"] for r in rs if r["cond"] == c]),
                               np.array([r["success"] for r in rs if r["cond"] == c], bool)), 2) for c in CONDS})


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2], sys.argv[3])
    elif cmd == "run":
        run(int(sys.argv[3]) if "--limit" in sys.argv else None)
    else:
        {"fetch": fetch, "report": report}[cmd]()
