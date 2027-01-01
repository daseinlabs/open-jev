"""Build the CTO demo folder on the Mac: index.html, data.js and clips/. Reads saved rows only, runs no model.

    .venv/bin/python <path>/demo/build.py <output folder>     # from a checkout with video_train, after the final report

Needs pilot/ beside demo/. TrafficQA clips have no stated licence: the folder stays on this Mac and is not uploaded.
Examples are picked by rule: shuffle with random.Random(7), then take the first few of each kind.
"""
import contextlib
import io
import json
import os
import random
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "pilot"), os.getcwd()]
NAMES = {"ours": "Our model", "base": "Base Qwen"}


def clip(src, dst):
    """Copy, or re-encode to H.264 when the browser may not play the codec (RoboFAC is AV1)."""
    import av
    with av.open(src) as a:
        s = a.streams.video[0]
        if s.codec_context.name == "h264" and src.endswith(".mp4"):
            shutil.copyfile(src, dst)
            return
        with av.open(dst, "w", options={"movflags": "faststart"}) as b:
            o = b.add_stream("libx264", rate=s.average_rate)
            o.width, o.height, o.pix_fmt = s.codec_context.width // 2 * 2, s.codec_context.height // 2 * 2, "yuv420p"
            for n, f in enumerate(a.decode(s)):
                f = f.reformat(o.width, o.height, "yuv420p")
                f.pts, f.time_base = n, 1 / s.average_rate
                f.pict_type = 0
                b.mux(o.encode(f))
            b.mux(o.encode())


def crash(out):
    import crash_controls as cc
    import crash_test
    from video_train import storage
    crash_test.dev_to_test()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cc.report()
    rep = json.loads(buf.getvalue())
    vec = max(("vector", "vector_option"), key=lambda c: rep["all"][c]["acc"])  # the better version, as in the bars
    names, rows = {"ours": "Our model", "base": "Base Qwen", vec: "Vector search"}, {}
    for r in map(json.loads, open(cc.path(None))):
        rows.setdefault(cc.key(r), {})[r["cond"]] = r
    qs = [r for _, rs in cc.dev(None) for r in rs]
    random.Random(7).shuffle(qs)
    ok = lambda r, c: rows[cc.key(r)][c]["correct"]
    kinds = ((5, lambda r: ok(r, "ours") and not ok(r, "base") and not ok(r, vec)),
             (3, lambda r: all(ok(r, c) for c in names)), (4, lambda r: not ok(r, "ours")))
    items = []
    for n, f in kinds:
        for r in [r for r in qs if f(r)][:n]:
            name = f"clips/crash{len(items):02d}.mp4"
            clip(storage.path(r["video"]), os.path.join(out, name))
            items.append({"clip": name, "question": r["question"], "options": r["options"], "answer": r["answer_id"],
                          "picks": {names[c]: rows[cc.key(r)][c]["pred"] for c in names}})
    random.Random(8).shuffle(items)
    return rep, items


def robot(out):
    import robot_yesno as ry
    from video_train import storage
    rows = [json.loads(l) for l in open(storage.path("vdm", "pilot", "robot_yesno_rows.jsonl"))]
    s, p = ry.summary(rows), {(r["cond"], r["qid"]): r["p_yes"] for r in rows}
    qs = [r for r in ry.load() if r["part"] == "test"]
    random.Random(7).shuffle(qs)
    says = lambda r, c: p[c, r["qid"]] >= s[c]["cutoff"]
    good = lambda r: says(r, "ours") == r["success"]
    items = []
    for f in (lambda r: good(r) and r["success"], lambda r: good(r) and not r["success"], lambda r: not good(r)):
        for r in [r for r in qs if f(r)][:2]:
            name = f"clips/robot{len(items)}.mp4"
            clip(r["file"], os.path.join(out, name))
            items.append({"clip": name, "question": r["question"], "options": ["Yes, it succeeds.", "No, it fails."],
                          "answer": 0 if r["success"] else 1,
                          "picks": {NAMES[c]: 0 if says(r, c) else 1 for c in NAMES},
                          "note": f"Our model gave success a {p['ours', r['qid']]:.0%} chance. It answers yes from {s['ours']['cutoff']:.0%}."})
    random.Random(8).shuffle(items)
    return s, items


def main(out):
    os.makedirs(os.path.join(out, "clips"), exist_ok=True)
    rep, ci = crash(out)
    rs, ri = robot(out)
    a = rep["all"]
    acc, lead = lambda c: a[c]["acc"], lambda c: a[c]["ours_minus"]
    vec = max(("vector", "vector_option"), key=acc)
    rival = max(("base", vec), key=acc)
    gap = acc("ours") - acc(rival)
    win = gap >= 0.10 and lead(rival)[0] > 0 and lead("ours_mid")[0] > 0
    pts = lambda c: f"{100 * lead(c)[0]:.0f} to {100 * lead(c)[2]:.0f} points"
    text = {
        "title": "It watches a crash and picks what went wrong",
        "lead": f"One small model, running on a laptop, answers {acc('ours'):.0%} of crash questions correctly. Base Qwen gets "
                f"{acc('base'):.0%} and vector search {acc(vec):.0%}. It always picks from a given list of answers.",
        "lead-note": f"{rep['n']:,} questions kept aside and scored once. The lead over {'base Qwen' if rival == 'base' else 'vector search'} is {pts(rival)} "
                     f"(95% range). " + ("This meets the rule set before scoring: at least 10 points ahead, and better than a single frame."
                                         if win else "This misses the rule set before scoring: at least 10 points ahead, and better than a single frame."),
        "crash-rule": "Chosen by a fixed rule from the 1,000 questions: 5 where only our model is right, 3 where all three are right "
                      "and 4 that our model gets wrong, in mixed order. The mix is not the real success rate.",
        "robot-lead": f"The same model judged {rs['ours']['acc']:.0%} of 96 real robot attempts correctly without training on robot clips. "
                      "A classifier trained for this one job did about as well, using about 117 labelled clips.",
        "robot-note": "Base Qwen is level with our model here, so this supports general video models, not our training. 40 labelled clips "
                      "set the yes or no cutoff. On a robot task left out of its training, the classifier fell to 68%.",
        "robot-rule": "Chosen by a fixed rule from the 96 attempts: 2 successes and 2 failures our model gets right, and 2 it gets wrong.",
    }
    # classifier and vector search scores: pilot/opponents/opp_out.txt
    data = {"text": text, "chance": rep["chance"], "crash": ci, "robot": ri,
            "crash_bars": [{"name": "Our model", "v": acc("ours"), "us": 1}, {"name": "Our model, one frame", "v": acc("ours_mid")},
                           {"name": "Base Qwen", "v": acc("base")}, {"name": "Our model, no video", "v": acc("ours_blank")},
                           {"name": "Vector search, better of two versions", "v": acc(vec)}],
            "robot_bars": [{"name": "Our model", "v": rs["ours"]["acc"], "us": 1}, {"name": "Base Qwen", "v": rs["base"]["acc"]},
                           {"name": "Classifier, 117 labelled clips", "v": .885}, {"name": "Classifier, new robot task", "v": .677},
                           {"name": "Our model, one frame", "v": rs["ours_mid"]["acc"]}, {"name": "Vector search", "v": .552}],
            "limits": [
                "The model does not show that it follows the order of events. In development tests, shuffling the frames did not change its crash score.",
                f"Part of its crash score comes from the wording of the questions. With no video it still gets {acc('ours_blank'):.0%}.",
                f"One frame is often enough for crashes: {acc('ours_mid'):.0%}, against {acc('ours'):.0%} with the full clip.",
                "Our model was trained on other clips from the same crash dataset. Other crash footage is untested.",
                "It can tell that a robot failed, but not why. Naming the cause was no better than chance.",
                "It always picks from the list, even if the true answer is missing.",
                "Large cloud models were not tested. They may be more accurate; this one runs locally."]}
    shutil.copyfile(os.path.join(HERE, "index.html"), os.path.join(out, "index.html"))
    with open(os.path.join(out, "data.js"), "w") as f:
        f.write("const DEMO=" + json.dumps(data).replace("</", "<\\/") + ";\n")
    print(json.dumps({"win": bool(win), "rival": rival, "text": text, "crash_bars": data["crash_bars"], "robot_bars": data["robot_bars"],
                      "limits": data["limits"], "clips": len(os.listdir(os.path.join(out, "clips")))}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
