"""Stage C data (docs/harness-plan.md §4-5): CCTV questions generated from the playbook templates.

    python -m video_train.cctv_data keys                 # MEVA video keys on S3 (listing only)
    python -m video_train.cctv_data index                # annotations -> candidate samples
    python -m video_train.cctv_data split                # camera split + selection + download batches (once)
    python -m video_train.cctv_data cut --batch 0        # render that batch's samples, delete its .avi files
    python -m video_train.cctv_data attrs --source mevid # attribute crops -> T6 / T7 samples (also pa100k, peta)
    python -m video_train.cctv_data sets                 # eval manifests cctv_dev / cctv_test (fixed before training)
    python -m video_train.cctv_data mix                  # Stage C training mix
    python -m video_train.cctv_data report --tag T --set cctv_dev   # per template / calibration / box test / slices
    python -m video_train.cctv_data hold --before stageB_ep1 --after stageC_ep1   # Stage A/B sets, paired

A sample = one target (a track or a static spot) over one window of one clip, with one or more
template questions about it; it is rendered once (``box_render``) with the target boxed and
packed as a multi-turn conversation, like the Stage A/B mixes. Answers come from MEVA activity
labels (rules in ``meva_samples``) or from attribute labels; the question text and options are
the playbook's, word for word.

MEVA activity names say what the camera sees: ``person_enters_scene_through_structure`` is a
person coming OUT of a door into view (T8 "comes out through"), ``..._exits_scene_...`` going in.

Files: ``<DATA_ROOT>/vdm/cctv/`` (samples, split, batches, snippets, rendered.jsonl) and
``vdm/manifests/cctv_{dev,test}.jsonl``, ``vdm/manifests/stageC_mix.jsonl``. MEVA videos are
downloaded by you into ``<LOCAL_CACHE>/meva/`` one batch at a time; ``cut`` deletes each video
once all its samples are rendered.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

import numpy as np

from . import storage
from .vdm_data import TRAIN_MIX, STAGEB_MIX, rows, write

SEED = 0
REPO = ("vdm", "raw", "meva", "meva-data-repo")
OUT = ("vdm", "cctv")
PLAYBOOK = os.path.join(os.path.dirname(__file__), "..", "harness", "playbooks", "abandoned_bag.yaml")
BUCKET = "https://mevadata-public-01.s3.amazonaws.com"
FPS = 30
TEST_CAMS, DEV_CAMS = 5, 3
CAP_TRAIN, CAP_EVAL = 500, 100      # samples per (template, answer) and split
BATCH_CLIPS = 100
PAIRED = {"T1", "T5", "T8", "T9"}
MIN_BOX_H = 16                      # smaller targets: every answer is `unclear`
ZONE = "the doorway"
MIX_SHARE = {"cctv": 0.80, "stageA": 0.15, "stageB": 0.05}
EVAL_SETS = {"cctv_dev": "vdm/manifests/cctv_dev.jsonl", "cctv_test": "vdm/manifests/cctv_test.jsonl"}


def out(*p):
    return storage.path(*OUT, *p)


def playbook():
    import yaml
    return yaml.safe_load(open(PLAYBOOK))


def question(pb, tid, slots):
    """(question text, options) of template ``tid`` with ``slots`` filled."""
    t = pb["templates"][tid]
    if tid == "T6":
        a = t["attributes"][slots["attribute"]]
        return t["question"].format(attribute_text=a["text"]), pb["vocab"][a["vocab"]] + ["unclear"]
    return t["question"].format(**slots), [o.format(**slots) for o in t["options"]]


def jl_write(path, rs):
    with storage.drive_guard(), open(path + ".tmp", "w") as f:
        for r in rs:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)


def jl_read(path):
    with storage.drive_guard():
        return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


# ------------------------------------------------------------------ MEVA keys and annotations
def keys(args):
    storage.require_root()
    found, token = {}, None
    for prefix in ("drops-123-r13/", "updates-r13/"):
        token = None
        while True:
            q = {"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}
            x = urllib.request.urlopen(f"{BUCKET}/?{urllib.parse.urlencode(q)}").read().decode()
            for k, s in re.findall(r"<Key>([^<]+\.avi)</Key>.*?<Size>(\d+)</Size>", x):
                found[os.path.basename(k).removesuffix(".r13.avi")] = {"key": k, "size": int(s)}
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
            if not m:
                break
            token = m.group(1)
    os.makedirs(out(), exist_ok=True)
    json.dump(found, open(out("meva_keys.json"), "w"))
    print(f"{len(found)} videos, {sum(v['size'] for v in found.values()) / 1e9:.0f} GB listed")


G0 = re.compile(r"'g0': '(\d+) (\d+) (\d+) (\d+)'")
ID1 = re.compile(r"'id1': (\d+)")
TS0 = re.compile(r"'ts0': (\d+)")
USED = {"person_puts_down_object", "person_picks_up_object", "person_transfers_object",
        "person_carries_heavy_object", "person_enters_scene_through_structure",
        "person_exits_scene_through_structure", "person_talks_to_person", "person_texts_on_phone",
        "person_talks_on_phone", "person_reads_document", "person_sits_down"}
P2P = {"person_talks_to_person", "person_transfers_object", "hand_interacts_with_person", "person_embraces_person"}


def _records(path, key):
    """The ``key`` dicts of a KPF yml file (one python-literal record per line)."""
    import ast
    for l in open(path):
        l = l.strip()
        if l.startswith("- {") and f"'{key}'" in l[:12]:
            yield ast.literal_eval(l[2:])[key]


def parse_clip(base):
    acts = []
    for a in _records(base + ".activities.yml", "act"):
        span = a["timespan"][0]["tsr0"]
        acts.append({"act": max(a["act2"], key=a["act2"].get), "span": [int(span[0]), int(span[1])],
                     "actors": {int(x["id1"]): tuple(x["timespan"][0]["tsr0"]) for x in a.get("actors", [])}})
    types = {int(t["id1"]): max(t["cset3"], key=t["cset3"].get) for t in _records(base + ".types.yml", "types")}
    geom = defaultdict(dict)
    if any(a["act"] in USED for a in acts):
        for l in open(base + ".geom.yml"):  # large: regex, not literal_eval
            g = G0.search(l)
            if g:
                geom[int(ID1.search(l).group(1))][int(TS0.search(l).group(1))] = tuple(map(int, g.groups()))
    return acts, types, geom


def boxes_in(track, f0, f1, step=3):
    return {f: b for f, b in track.items() if f0 <= f <= f1 and (f - f0) % step == 0} or \
        {f: b for f, b in track.items() if f0 <= f <= f1}


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def meva_samples(clip, acts, types, geom):
    """Samples of one clip: {target, window, view, boxes, questions:[(template, slots, answer)]}."""
    sm = {}

    def add(target, f0, f1, view, boxes, tid, answer, slots=None):
        f0 = max(0, f0)
        if not boxes:
            return
        k = (target, f0, f1, view)
        s = sm.setdefault(k, {"target": target, "window": [f0, f1], "view": view,
                              "boxes": {str(f): b for f, b in boxes.items()}, "questions": []})
        if all(q[0] != tid for q in s["questions"]):
            s["questions"].append([tid, slots or {}, answer])

    p2p = [(a, set(a["actors"])) for a in acts if a["act"] in P2P]
    busy = {i for a in acts if a["act"] in {"person_puts_down_object", "person_picks_up_object",
                                            "person_transfers_object"} for i in a["actors"]}
    for a in acts:
        act, (s0, s1) = a["act"], a["span"]
        persons = [i for i in a["actors"] if types.get(i) == "person" and geom.get(i)]
        objs = [i for i in a["actors"] if types.get(i) in ("bag", "other") and geom.get(i)]
        w0, w1 = s0 - FPS, s1 + FPS
        if act in ("person_puts_down_object", "person_picks_up_object"):
            down = act == "person_puts_down_object"
            for p in persons:
                add(f"p{p}", w0, w1, "target", boxes_in(geom[p], w0, w1), "T5", "puts it down" if down else "picks it up")
            for o in objs:
                tr = geom[o]
                spot = tr[max(tr)] if down else tr[min(tr)]
                kind = "a bag or luggage" if types[o] == "bag" else "another object"
                add(f"o{o}", min(tr), max(tr), "target", boxes_in(tr, min(tr), max(tr)), "T1", kind)
                if types[o] != "bag":  # T3 / T4 ask about "the bag"
                    continue
                if down:
                    add(f"s{o}", s0 - 3 * FPS, s1 + 2 * FPS, "target", {s0: spot, s1 + 2 * FPS: spot}, "T4",
                        "a person puts it down")
                else:
                    add(f"s{o}", s0 - 4 * FPS, s0 - 10, "target", {s0 - 4 * FPS: spot, s0 - 10: spot}, "T4",
                        "it is already there from the start")
                before, after = (s0 - 3 * FPS, s0 - 2 * FPS), (s1 + FPS // 2, s1 + 3 * FPS // 2)
                there, empty = (after, before) if down else (before, after)
                add(f"s{o}", *there, "target", {there[0]: spot, there[1]: spot}, "T3", "a bag is there")
                add(f"s{o}", *empty, "target", {empty[0]: spot, empty[1]: spot}, "T3", "no bag is there")
        elif act == "person_transfers_object" and len(persons) == 2 and objs:
            tr = geom[objs[0]]
            first, last = centre(tr[min(tr)]), centre(tr[max(tr)])

            def near(pt, f):
                d = {p: math.dist(pt, centre(geom[p][min(geom[p], key=lambda t: abs(t - f))])) for p in persons}
                return min(d, key=d.get)
            giver, receiver = near(first, min(tr)), near(last, max(tr))
            if giver != receiver:
                add(f"p{giver}", w0, w1, "target", boxes_in(geom[giver], w0, w1), "T5", "hands it to another person")
                add(f"p{giver}", w0, w1, "target", boxes_in(geom[giver], w0, w1), "T9", "hands over an object")
                add(f"p{receiver}", w0, w1, "target", boxes_in(geom[receiver], w0, w1), "T9", "receives an object")
        elif act == "person_carries_heavy_object":
            for p in persons:
                if p not in busy:
                    add(f"p{p}", s0, min(s1, s0 + 8 * FPS), "target", boxes_in(geom[p], s0, min(s1, s0 + 8 * FPS)),
                        "T5", "keeps carrying it")
        elif act in ("person_enters_scene_through_structure", "person_exits_scene_through_structure"):
            ans = "comes out through {zone}" if "enters" in act else "goes in through {zone}"
            for p in persons:
                add(f"p{p}", s0 - FPS, s1 + FPS, "scene", boxes_in(geom[p], s0 - FPS, s1 + FPS), "T8",
                    ans.format(zone=ZONE), {"zone": ZONE})
        elif act == "person_talks_to_person":
            for p in persons:
                if not any(p in ids and b["act"] != act and b["span"][0] < s1 and s0 < b["span"][1] for b, ids in p2p):
                    e = min(s1, s0 + 8 * FPS)
                    add(f"p{p}", s0, e, "target", boxes_in(geom[p], s0, e), "T9", "talks with someone without an exchange")
        elif act in USED:  # texting / phone / reading / sitting down, alone
            for p in persons:
                if not any(p in ids and b["span"][0] < s1 and s0 < b["span"][1] for b, ids in p2p):
                    e = min(s1, s0 + 8 * FPS)
                    add(f"p{p}", s0, e, "target", boxes_in(geom[p], s0, e), "T9", "no interaction with another person")
    out_ = []
    for s in sm.values():
        hs = [b[3] - b[1] for b in s["boxes"].values()]
        s["box_h"] = float(np.median(hs))
        if s["box_h"] < MIN_BOX_H:
            for q in s["questions"]:
                q[2] = "unclear"
        f0, f1 = s["window"]
        s["n_persons"] = sum(1 for i, tr in geom.items() if types.get(i) == "person" and any(f0 <= t <= f1 for t in tr))
        s["clip"] = clip
        out_.append(s)
    return out_


def index(args):
    storage.require_root()
    repo = storage.path(*REPO)
    files = sorted(glob.glob(os.path.join(repo, "annotation/DIVA-phase-2/MEVA/kitware*/**/*.activities.yml"),
                           recursive=True))
    if not files:
        sys.exit(f"no MEVA annotations under {repo}: clone the annotation repo there first")
    samples = []
    for i, f in enumerate(files):
        base = f.removesuffix(".activities.yml")
        samples += meva_samples(os.path.basename(base), *parse_clip(base))
        if i % 200 == 0:
            print(f"{i}/{len(files)} clips, {len(samples)} samples", flush=True)
    for s in samples:
        s["sid"] = f"{s['clip']}.{s['target']}.{s['window'][0]}-{s['window'][1]}.{s['view'][0]}"
        s["cam"] = s["clip"].rsplit(".", 1)[1]
    jl_write(out("samples_all.jsonl"), samples)
    c = Counter((q[0], q[2]) for s in samples for q in s["questions"])
    for k, n in sorted(c.items()):
        print(f"{k[0]} {k[1]:45s} {n}")
    print(f"{len(samples)} samples, {len({s['clip'] for s in samples})} clips")


# ------------------------------------------------------------------ split, selection, batches
def indoor():
    """{(camera, date)} that were indoors that day (the status can change day to day)."""
    p = storage.path(*REPO, "metadata", "meva-camera-daily-status.txt")
    return {tuple(l.strip().split("|")[:2]) for l in open(p) if l.strip().endswith("|int")}


def pairs(sel):
    """Box test: same clip and template (T1/T5/T8/T9), different answers, window IoU >= 0.8 -> union window.

    Time-dependent templates (T3, T4) are not paired: a wider window can change their answer."""
    by = defaultdict(list)
    for s in sel:
        for q in s["questions"]:
            if q[0] in PAIRED:
                by[(s["clip"], q[0])].append((s, q[2]))
    n = 0
    for items in by.values():
        used = set()
        for i, (a, xa) in enumerate(items):
            for b, xb in items[i + 1:]:
                if a["sid"] in used or b["sid"] in used or xa == xb or a["target"] == b["target"] or a["view"] != b["view"]:
                    continue
                (a0, a1), (b0, b1) = a["window"], b["window"]
                inter = min(a1, b1) - max(a0, b0)
                if inter >= 0.8 * (max(a1, b1) - min(a0, b0)):
                    w = [min(a0, b0), max(a1, b1)]
                    a["window"], b["window"] = w, list(w)
                    a["pair_id"] = b["pair_id"] = f"pair{n}"
                    used |= {a["sid"], b["sid"]}
                    n += 1
    return n


def split(args):
    storage.require_root()
    if os.path.exists(out("split.json")) and not args.force:
        sys.exit("split.json exists (the split is fixed); pass --force to redo it")
    samples = jl_read(out("samples_all.jsonl"))
    keyed = json.load(open(out("meva_keys.json")))
    samples = [s for s in samples if s["clip"] in keyed]
    cams = sorted({s["cam"] for s in samples})
    rng = random.Random(SEED)
    inside = {c for c, _ in indoor()} & set(cams)
    test = set(rng.sample(sorted(inside), 1)) if inside else set()
    rest = [c for c in cams if c not in test]
    rng.shuffle(rest)
    test |= set(rest[:TEST_CAMS - len(test)])
    rest = [c for c in rest if c not in test]
    dev = set(rest[:DEV_CAMS])
    sp = {c: "test" if c in test else "dev" if c in dev else "train" for c in cams}
    sel, rng = [], random.Random(f"{SEED}-select")
    for part, cap in (("train", CAP_TRAIN), ("dev", CAP_EVAL), ("test", CAP_EVAL)):
        pool = [s for s in samples if sp[s["cam"]] == part]
        rng.shuffle(pool)
        count, keep = Counter(), []
        for s in pool:
            ks = [(q[0], q[2]) for q in s["questions"]]
            if any(count[k] < cap for k in ks):
                keep.append(s)
                count.update(ks)
        for s in keep:
            s["split"] = part
        sel += keep
    n_pairs = pairs([s for s in sel if s["split"] != "train"])
    clips = sorted({s["clip"] for s in sel}, key=lambda c: ({"test": 0, "dev": 1, "train": 2}[sp[c.rsplit('.', 1)[1]]], c))
    os.makedirs(out("batches"), exist_ok=True)
    for f in glob.glob(out("batches", "*.txt")):
        os.remove(f)
    for b in range(0, len(clips), BATCH_CLIPS):
        with open(out("batches", f"batch_{b // BATCH_CLIPS:02d}.txt"), "w") as f:
            f.write("\n".join(f"{BUCKET}/{keyed[c]['key']}" for c in clips[b:b + BATCH_CLIPS]) + "\n")
    jl_write(out("samples.jsonl"), sel)
    gb = sum(keyed[c]["size"] for c in clips) / 1e9
    meta = {"seed": SEED, "test_cams": sorted(test), "dev_cams": sorted(dev), "indoor_cams": sorted(inside),
            "samples": dict(Counter(s["split"] for s in sel)), "box_pairs": n_pairs, "clips": len(clips),
            "batches": math.ceil(len(clips) / BATCH_CLIPS), "download_gb": round(gb, 1),
            "questions": {f"{p}:{t}:{a}": n for (p, t, a), n in sorted(Counter(
                (s["split"], q[0], q[2]) for s in sel for q in s["questions"]).items())}}
    json.dump(meta, open(out("split.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "questions"}, indent=1))


# ------------------------------------------------------------------ rendering
def rendered():
    return {r["sid"]: r for r in jl_read(out("rendered.jsonl"))}


def cut(args):
    from .box_render import render
    storage.require_root()
    urls = open(out("batches", f"batch_{args.batch:02d}.txt")).read().split()
    names = {os.path.basename(u).removesuffix(".r13.avi"): os.path.basename(u) for u in urls}
    done = rendered()
    by = defaultdict(list)
    for s in jl_read(out("samples.jsonl")):
        if s["clip"] in names and s["sid"] not in done:
            by[s["clip"]].append(s)
    os.makedirs(out("snippets"), exist_ok=True)
    src_dir = os.path.join(storage.LOCAL_CACHE, "meva")
    missing = [c for c in names if by.get(c) and not os.path.exists(os.path.join(src_dir, names[c]))]
    if missing:
        print(f"{len(missing)} videos of this batch not downloaded yet (e.g. {missing[0]}); they are skipped")
    for clip, ss in by.items():
        src = os.path.join(src_dir, names[clip])
        if not os.path.exists(src):
            continue
        ok = True
        for s in ss:
            rel = os.path.join(*OUT, "snippets", s["sid"] + ".mp4")
            try:
                info = render(src, *s["window"], {int(f): b for f, b in s["boxes"].items()}, storage.path(rel), s["view"])
            except RuntimeError as e:
                print(f"skip {s['sid']}: {e}")
                ok = False
                continue
            with storage.drive_guard(), open(out("rendered.jsonl"), "a") as f:
                f.write(json.dumps({"sid": s["sid"], "video": rel, **info}) + "\n")
        if ok:
            os.remove(src)
        print(f"{clip}: {len(ss)} samples", flush=True)
    for clip, fn in names.items():  # clips whose samples were all rendered earlier
        p = os.path.join(src_dir, fn)
        if not by.get(clip) and os.path.exists(p):
            os.remove(p)


# ------------------------------------------------------------------ attribute sets
MEVID_LABELS = os.path.join(os.path.dirname(__file__), "..", "data", "mevid_outfit_labels.jsonl")
ATTRS = ("upper_colour", "lower_colour", "upper_type", "lower_type", "carry", "headwear")


def attr_questions(pb, lab, rng):
    """Two T6 questions (attributes known) and one T7 (true description or one attribute swapped)."""
    known = [a for a in ATTRS if lab.get(a) not in (None, "unclear")]
    qs = [["T6", {"attribute": a}, lab[a]] for a in rng.sample(known, min(2, len(known)))]
    need = ("upper_colour", "upper_type", "lower_colour", "lower_type", "carry")
    if all(lab.get(a) not in (None, "unclear") for a in need):
        d = {a: lab[a] for a in need}
        ans = "matches"
        if rng.random() < 0.5:
            a = rng.choice(need)
            vocab = pb["vocab"][pb["templates"]["T6"]["attributes"][a]["vocab"]]
            d[a] = rng.choice([v for v in vocab if v != lab[a]])
            ans = "does not match"
        qs.append(["T7", d, ans])
    return qs


def mevid_items():
    """(id, image path, labels, split): MEVID test identities -> dev/test halves by person."""
    crops = json.load(open(storage.path("vdm", "raw", "mevid", "outfits.json")))
    labels = {r["outfit"]: r for r in map(json.loads, open(MEVID_LABELS))}
    for key, o in sorted(crops.items()):
        if key not in labels:
            continue
        part = "train" if o["split"] == "train" else ("dev" if int(o["person"]) % 2 else "test")
        for n in o["crops"]:
            p = storage.path("vdm", "raw", "mevid", "crops", f"bbox_{o['split']}", o["person"], n)
            if os.path.exists(p):
                yield n.removesuffix(".jpg"), p, labels[key], part


def attrs(args):
    from .box_render import render_image
    from . import attr_sets
    storage.require_root()
    pb, rng = playbook(), random.Random(f"{SEED}-{args.source}")
    items = mevid_items() if args.source == "mevid" else attr_sets.items(args.source, args.limit)
    path = out(f"attr_{args.source}.jsonl")
    done = {r["sid"] for r in jl_read(path)}
    os.makedirs(out("attr", args.source), exist_ok=True)
    n = 0
    for iid, img, lab, part in items:
        sid = f"{args.source}.{iid}"
        if sid in done:
            continue
        rel = os.path.join(*OUT, "attr", args.source, iid + ".mp4")
        info = render_image(img, storage.path(rel))
        s = {"sid": sid, "clip": args.source, "cam": args.source, "split": part, "view": "target",
             "questions": attr_questions(pb, lab, rng), "video": rel, "box_h": info["box_h"], "n_persons": 1}
        with storage.drive_guard(), open(path, "a") as f:
            f.write(json.dumps(s) + "\n")
        n += 1
    print(f"{args.source}: {n} new samples -> {path}")


# ------------------------------------------------------------------ eval sets and mix
def all_samples():
    """Rendered MEVA samples + attribute samples, each with its video path."""
    rd = rendered()
    ss = [{**s, "video": rd[s["sid"]]["video"]} for s in jl_read(out("samples.jsonl")) if s["sid"] in rd]
    for f in sorted(glob.glob(out("attr_*.jsonl"))):
        ss += jl_read(f)
    return ss


def sets(args):
    storage.require_root()
    pb = playbook()
    inside = indoor()
    for part in ("dev", "test"):
        name = f"cctv_{part}"
        if os.path.exists(storage.path(EVAL_SETS[name])) and not args.force:
            sys.exit(f"{EVAL_SETS[name]} exists (eval sets are fixed before training); --force to rebuild")
        rs = []
        for s in all_samples():
            if s["split"] != part:
                continue
            for i, (tid, slots, ans) in enumerate(s["questions"]):
                text, opts = question(pb, tid, slots)
                rs.append({"source": "cctv", "video_id": s["sid"], "qid": f"{s['sid']}:{i}", "type": tid,
                           "question": text, "options": opts, "answer_id": opts.index(ans), "video": s["video"],
                           "cam": s["cam"], "origin": "meva" if "window" in s else s["clip"],
                           "box_h": s["box_h"], "n_persons": s["n_persons"], "pair_id": s.get("pair_id"),
                           "indoor": (s["cam"], s["clip"][:10]) in inside})
        write(EVAL_SETS[name], rs)
        print(f"{name}: {len(rs)} questions, {len({r['video_id'] for r in rs})} videos, "
              f"{dict(sorted(Counter(r['type'] for r in rs).items()))}")


def mix(args):
    from .qwen3vl import LETTERS, mc_text
    storage.require_root()
    rel = "vdm/manifests/stageC_mix.jsonl"
    if os.path.exists(storage.path(rel)) and not args.force:
        sys.exit(f"{rel} exists; pass --force to rebuild it")
    pb = playbook()
    items = []
    for s in all_samples():
        if s["split"] != "train":
            continue
        t = []
        for tid, slots, ans in s["questions"]:
            text, opts = question(pb, tid, slots)
            t.append([mc_text(text, opts), LETTERS[opts.index(ans)]])
        if not t:  # every attribute "unclear": nothing to ask, and an empty chat crashes training
            continue
        items.append({"source": "cctv_meva" if "window" in s else f"cctv_{s['clip']}", "video_id": s["sid"],
                      "video": s["video"], "questions": len(t), "turns": t})
    n = len(items)
    a = random.Random(f"{SEED}-A").sample(rows(TRAIN_MIX), round(n * MIX_SHARE["stageA"] / MIX_SHARE["cctv"]))
    b_pool = [r for r in rows(STAGEB_MIX) if r["source"] == "trafficqa"]
    b = random.Random(f"{SEED}-B").sample(b_pool, round(n * MIX_SHARE["stageB"] / MIX_SHARE["cctv"]))
    items += a + b
    random.Random(SEED).shuffle(items)
    write(rel, items)
    c = Counter(i["source"] for i in items)
    print(f"{len(items)} videos, {sum(len(i['turns']) for i in items)} turns: {dict(c)}")
    print(f"python -m video_train.vdm_train train --tag stageC_ep1 --mix {rel} --lr 5e-5 "
          f"--init-adapter \"{storage.path('vdm', 'checkpoints', 'stageB_ep1')}\"")


# ------------------------------------------------------------------ reports
def ece(conf, right, bins=10):
    conf, right = np.asarray(conf), np.asarray(right, float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(right[idx == i].mean() - conf[idx == i].mean()) * (idx == i).mean()
                     for i in range(bins) if (idx == i).any()))


def ci(x):
    x = np.asarray(x, float)
    return 1.96 * math.sqrt(x.mean() * (1 - x.mean()) / len(x)) if len(x) else 0.0


def report(args):
    storage.require_root()
    tau = playbook()["tau"]
    man = {r["qid"]: r for r in rows(EVAL_SETS[args.set])}
    res = [json.loads(l) for l in open(storage.path("vdm", "results", "stage1", args.tag, f"{args.set}.jsonl"))]
    rs = [{**man[str(r["qid"])], **r} for r in res if str(r["qid"]) in man]

    def stats(sub):
        conf = [max(r["probs"]) for r in sub]
        right = [r["correct"] for r in sub]
        onehot = [np.eye(len(r["probs"]))[r["answer_id"]] for r in sub]
        brier = float(np.mean([np.sum((np.array(r["probs"]) - o) ** 2) for r, o in zip(sub, onehot)]))
        used = [r for r in sub if max(r["probs"]) >= tau and r["options"][r["pred"]] != "unclear"]
        sel = f"{np.mean([r['correct'] for r in used]):.1%}" if used else "–"
        return (f"| {len(sub)} | {np.mean(right):.1%} ± {ci(right):.1%} | {ece(conf, right):.3f} | {brier:.3f} "
                f"| {sel} | {len(used) / len(sub):.1%} |")

    head = "| n | accuracy | ECE | Brier | selective acc (p ≥ τ, not unclear) | coverage |"
    lines = [f"# Stage C eval: {args.tag} on {args.set} (τ = {tau})", "", "## Per template", "",
             "| template " + head, "|---" * 7 + "|"]
    for t in sorted({r["type"] for r in rs}):
        lines.append(f"| {t} " + stats([r for r in rs if r["type"] == t]))
    lines.append("| all " + stats(rs))
    pr = defaultdict(list)
    for r in rs:
        if r.get("pair_id"):
            pr[(r["pair_id"], r["type"])].append(r)
    full = [v for v in pr.values() if len(v) == 2]
    lines += ["", "## Box test", "", f"{len(full)} pairs (same clip and question, box on two people with "
              f"different answers): both right {np.mean([all(x['correct'] for x in v) for v in full]):.1%}, "
              f"same answer for both boxes {np.mean([v[0]['pred'] == v[1]['pred'] for v in full]):.1%} "
              "(lower is better)." if full else "no pairs"]
    lines += ["", "## Slices", "", "| slice " + head, "|---" * 7 + "|"]
    for name, f in [("box < 40 px", lambda r: r["box_h"] < 40), ("box 40-80 px", lambda r: 40 <= r["box_h"] <= 80),
                    ("box > 80 px", lambda r: r["box_h"] > 80), ("persons ≤ 2", lambda r: r["n_persons"] <= 2),
                    ("persons 3-6", lambda r: 3 <= r["n_persons"] <= 6), ("persons > 6", lambda r: r["n_persons"] > 6),
                    ("indoor", lambda r: r["indoor"]), ("outdoor", lambda r: not r["indoor"] and r["origin"] == "meva"),
                    ("MEVA", lambda r: r["origin"] == "meva"), ("MEVID", lambda r: r["origin"] == "mevid")]:
        sub = [r for r in rs if f(r)]
        if sub:
            lines.append(f"| {name} " + stats(sub))
    lines += ["", "IR / night: no labelled data (MEVA's IR cameras are unannotated). Latency: model compute "
              "only (`question_s`, `video_s`); decode apart (`decode_s`)."]
    text = "\n".join(lines) + "\n"
    p = storage.path("vdm", "results", "stage1", args.tag, f"{args.set}_cctv.md")
    open(p, "w").write(text)
    print(text)


def hold(args):
    """Stage A/B sets: paired before/after, exact McNemar on the flips (as the Stage B check)."""
    from scipy.stats import binomtest
    from .vdm_eval import SETS
    storage.require_root()
    lines = [f"# Stage A/B hold: {args.before} -> {args.after}", "",
             "| set | n | before | after | lost | gained | p |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name in SETS:
        if name.startswith("cctv"):
            continue
        ps = [storage.path("vdm", "results", "stage1", t, f"{name}.jsonl") for t in (args.before, args.after)]
        if not all(os.path.exists(p) for p in ps):
            continue
        b, a = ({(r["video_id"], str(r["qid"])): bool(r["correct"]) for r in map(json.loads, open(p))} for p in ps)
        k = sorted(set(a) & set(b))
        lost = sum(b[x] and not a[x] for x in k)
        gained = sum(a[x] and not b[x] for x in k)
        p = binomtest(gained, lost + gained, 0.5).pvalue if lost + gained else 1.0
        lines.append(f"| {name} | {len(k)} | {np.mean([b[x] for x in k]):.1%} | {np.mean([a[x] for x in k]):.1%} "
                     f"| {lost} | {gained} | {p:.3f} |")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("keys", "index"):
        sub.add_parser(n)
    for n in ("split", "sets", "mix"):
        sub.add_parser(n).add_argument("--force", action="store_true")
    sub.add_parser("cut").add_argument("--batch", type=int, required=True)
    a = sub.add_parser("attrs")
    a.add_argument("--source", choices=("mevid", "pa100k", "peta"), required=True)
    a.add_argument("--limit", type=int, default=0, help="pa100k / peta: at most this many images (0: all)")
    r = sub.add_parser("report")
    r.add_argument("--tag", required=True)
    r.add_argument("--set", choices=EVAL_SETS, default="cctv_dev")
    h = sub.add_parser("hold")
    h.add_argument("--before", required=True)
    h.add_argument("--after", required=True)
    args = ap.parse_args(argv)
    try:
        {"keys": keys, "index": index, "split": split, "cut": cut, "attrs": attrs, "sets": sets, "mix": mix,
         "report": report, "hold": hold}[args.cmd](args)
    except storage.DriveMissing as exc:
        sys.exit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
