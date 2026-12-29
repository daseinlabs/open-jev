"""Build the fixed pilot question files (robot, hazard) from the public labels. Run once, before any scores.

    python pilot/build.py <dir with RoboFAC test_qa_realworld json files> <iSafetyBench hazard_mcq_single.json> <RoboFAC file list json>

Crash questions come from trafficqa_dev on the data drive, so ``pilot/run.py`` picks those itself.
Every clip or source video used here must be left out of the final test.
"""
import collections
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HF = "https://huggingface.co/datasets"
ROBOT_OPTIONS = ["It succeeds at the task.",
                 "It fails: the gripper does not hold the object properly (grasping error).",
                 "It fails: the gripper or object is in the wrong position (position deviation).",
                 "It fails: the gripper or object is turned to the wrong angle (orientation deviation)."]
ROBOT_LABEL = {None: 0, "Grasping error.": 1, "Position deviation.": 2, "Orientation deviation.": 3}


def robot(src, listing):
    exists = {x["path"] for x in json.load(open(listing))}
    by = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(src, "*realworld*.json"))):
        for v in json.load(open(f)).values():
            a = v["annos"]
            label = a["Failure identification"][1]["value"] if "Failure identification" in a else None
            if "observation.images.above" in v["video"] and f"realworld_data/{v['video']}" in exists:
                by[(ROBOT_LABEL[label], v["task"])].append((v["video"], a["Task identification"][1]["value"]))
    rng, out = random.Random(0), []
    for label in range(4):
        cells = [k for k in sorted(by) if k[0] == label]
        for c in cells:
            rng.shuffle(by[c])
        for i in range(10):  # 10 per answer, spread over the tasks
            c = cells[i % len(cells)]
            video, task = by[c].pop()
            order = list(range(4))
            rng.shuffle(order)
            out.append({"source": "robofac", "group": video.replace("observation.images.above/", ""), "type": c[1],
                        "question": f'The robot arm was told: "{task}" What happens in the video?',
                        "options": [ROBOT_OPTIONS[j] for j in order], "answer_id": order.index(label),
                        "class": label, "url": f"{HF}/MINT-SJTU/RoboFAC-dataset/resolve/main/realworld_data/{video}"})
    return out


def hazard(path):
    by = collections.defaultdict(dict)
    for r in json.load(open(path)):  # one question per clip: the first listed
        by[r["video_name"].split("_trim_")[0]].setdefault(r["video_name"], r)
    rng, out, used = random.Random(0), [], collections.Counter()
    vids = sorted(by)
    rng.shuffle(vids)
    n_videos = 0
    for v in vids:  # 20 source videos, up to 2 clips each, no answer more than 3 times
        clips = sorted(by[v].values(), key=lambda r: r["video_name"])
        rng.shuffle(clips)
        take = []
        for r in clips:
            if len(take) < 2 and used[r["chosen_gt_action"]] < 3:
                take.append(r)
                used[r["chosen_gt_action"]] += 1
        if len(take) < 2:
            for r in take:
                used[r["chosen_gt_action"]] -= 1
            continue
        for r in take:
            out.append({"source": "isafety", "group": v, "type": r["chosen_gt_action"],
                        "question": "Which one of these is most clearly happening in the video?",
                        "options": r["choices"], "answer_id": r["answer_index"], "class": r["chosen_gt_action"],
                        "url": f"{HF}/raiyaanabdullah/isafety-bench/resolve/main/hazard/{r['video_name']}"})
        n_videos += 1
        if n_videos == 20:
            break
    return out


if __name__ == "__main__":
    for name, rs in (("robot", robot(sys.argv[1], sys.argv[3])), ("hazard", hazard(sys.argv[2]))):
        for i, r in enumerate(rs):
            r["qid"] = f"{name}{i:02d}"
        with open(os.path.join(HERE, f"{name}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rs)
        print(name, len(rs), "questions,", len({r["group"] for r in rs}), "groups; answers",
              dict(collections.Counter(r["answer_id"] for r in rs)))
