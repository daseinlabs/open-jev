"""Build the CTO demo page (robot success checks) from saved results. Runs no model.

    python demo/build.py <folder with yn*.mp4> <output folder>

Inputs: robot_results.json (96 fresh RoboFAC clips, MIT licence; written by pilot/opponents/paired.py).
Example clips are picked by rule: shuffle with random.Random(7); first 3 successes and 3 failures our model judges
correctly, then the first 2 it gets wrong.
"""
import json
import os
import random
import shutil
import sys

import av

HERE = os.path.dirname(os.path.abspath(__file__))
WHO = {"ours": "Our model", "base": "Base Qwen", "classifier_new": "Classifier new to this task", "vector": "Vector search"}


def h264(src, dst):
    """Re-encode: RoboFAC is AV1, which Safari on many Macs cannot play."""
    with av.open(src) as a, av.open(dst, "w", options={"movflags": "faststart"}) as b:
        s = a.streams.video[0]
        o = b.add_stream("libx264", rate=s.average_rate)
        o.width, o.height, o.pix_fmt = s.codec_context.width, s.codec_context.height, "yuv420p"
        for n, f in enumerate(a.decode(s)):
            f = f.reformat(format="yuv420p")
            f.pts, f.time_base, f.pict_type = n, 1 / s.average_rate, 0
            b.mux(o.encode(f))
        b.mux(o.encode())


def main(clips, out):
    os.makedirs(os.path.join(out, "clips"), exist_ok=True)
    rows = json.load(open(os.path.join(HERE, "robot_results.json")))

    def acc(c):
        part = lambda y: [r["say"][c] == y for r in rows if r["success"] == y]
        return sum(sum(part(y)) / len(part(y)) for y in (True, False)) / 2
    random.Random(7).shuffle(rows)
    good = lambda r: r["say"]["ours"] == r["success"]
    pick = ([r for r in rows if good(r) and r["success"]][:3] + [r for r in rows if good(r) and not r["success"]][:3]
            + [r for r in rows if not good(r)][:2])
    random.Random(8).shuffle(pick)
    items = []
    for i, r in enumerate(pick):
        name = f"clips/robot{i + 1}.mp4"
        h264(os.path.join(clips, r["id"] + ".mp4"), os.path.join(out, name))
        items.append({"clip": name, "question": r["q"], "options": ["Yes, it succeeds.", "No, it fails."],
                      "answer": 0 if r["success"] else 1, "picks": {WHO[c]: 0 if r["say"][c] else 1 for c in WHO}})
    bar = lambda name, c, us=0: {"name": name, "v": acc(c), "us": us}
    data = {"robot": items,
            "robot_bars": [bar("Classifier trained on this task", "classifier"), bar("Our model", "ours", 1), bar("Base Qwen", "base", 1),
                           bar("Classifier new to the task", "classifier_new"), bar("Vector search", "vector")],
            "crash_bars": [{"name": "Base Qwen", "v": .5, "us": 1}, {"name": "Our model", "v": .454, "us": 1}, {"name": "Vector search", "v": .367}],
            "crash_chance": .301}
    shutil.copyfile(os.path.join(HERE, "index.html"), os.path.join(out, "index.html"))
    with open(os.path.join(out, "data.js"), "w") as f:
        f.write("const DEMO=" + json.dumps(data).replace("</", "<\\/") + ";\n")
    print(json.dumps(data["robot_bars"]), [r["id"] for r in pick])


if __name__ == "__main__":
    main(*sys.argv[1:])
