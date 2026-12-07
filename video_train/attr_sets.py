"""Pedestrian-attribute sets -> playbook vocabularies (T6 / T7 training only, never shown in demos).

    PA-100K (CC BY 4.0): <DATA_ROOT>/vdm/raw/pa100k/  annotation.mat + the images (any folder depth)
    PETA (research only): <DATA_ROOT>/vdm/raw/peta/   the unzipped PETA.zip (<subset>/archive/Label.txt)

An attribute is set only when the source says so unambiguously; anything else is left out (the
question generator then skips it). PA-100K has no colours; PETA does.
"""
from __future__ import annotations

import glob
import os
import random
from collections import defaultdict

from . import storage

COLOUR = {"Black": "black", "White": "white", "Grey": "grey", "Red": "red", "Blue": "blue", "Green": "green",
          "Yellow": "yellow or orange", "Orange": "yellow or orange", "Brown": "brown or beige",
          "Pink": "pink or purple", "Purple": "pink or purple"}


def _one(vals):
    vals = set(vals)
    return vals.pop() if len(vals) == 1 else None


def _images(root):
    found = {}
    for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            found.setdefault(os.path.basename(p), p)
    return found


def pa100k():
    from scipy.io import loadmat
    root = storage.path("vdm", "raw", "pa100k")
    m = loadmat(os.path.join(root, "annotation.mat"))
    names = [str(a[0][0]) for a in m["attributes"]]
    imgs = _images(root)
    for part in ("train", "val", "test"):
        for n, lab in zip(m[f"{part}_images_name"], m[f"{part}_label"]):
            fn = str(n[0][0])
            on = {a for a, v in zip(names, lab) if v}
            d = {"upper_type": "jacket or coat" if "LongCoat" in on else
                 _one(["t-shirt or short sleeves"] * ("ShortSleeve" in on) + ["long sleeves or jumper"] * ("LongSleeve" in on)),
                 "lower_type": _one(["trousers"] * ("Trousers" in on) + ["shorts"] * ("Shorts" in on)
                                    + ["skirt or dress"] * ("Skirt&Dress" in on)),
                 "headwear": "a hat or cap" if "Hat" in on else "none"}
            carry = (["a backpack"] * ("Backpack" in on) + ["a handbag or shoulder bag"] * bool({"HandBag", "ShoulderBag"} & on)
                     + ["another object"] * ("HoldObjectsInFront" in on))
            d["carry"] = _one(carry) if carry else "nothing"
            if fn in imgs:
                yield fn.rsplit(".", 1)[0], imgs[fn], {k: v for k, v in d.items() if v}, "train"


def peta():
    root = storage.path("vdm", "raw", "peta")
    for label in glob.glob(os.path.join(root, "**", "archive", "Label.txt"), recursive=True):
        d = os.path.dirname(label)
        files = defaultdict(list)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                files[f.split("_")[0].split(".")[0]].append(f)
        sub = os.path.basename(os.path.dirname(d))
        for line in open(label, errors="ignore"):
            pid, *tags = line.split()
            pid = pid.split(".")[0]
            if not tags:
                continue
            on = set(tags)
            up = _one(COLOUR[t[9:]] for t in on if t.startswith("upperBody") and t[9:] in COLOUR)
            lo = _one(COLOUR[t[9:]] for t in on if t.startswith("lowerBody") and t[9:] in COLOUR)
            ut = _one(["jacket or coat"] * ("upperBodyJacket" in on)
                      + ["t-shirt or short sleeves"] * bool({"upperBodyTshirt", "upperBodyShortSleeve"} & on)
                      + ["long sleeves or jumper"] * bool({"upperBodySweater", "upperBodyLongSleeve"} & on))
            lt = _one(["trousers"] * bool({"lowerBodyTrousers", "lowerBodyJeans"} & on)
                      + ["shorts"] * ("lowerBodyShorts" in on)
                      + ["skirt or dress"] * bool({"lowerBodySkirt", "lowerBodyShortSkirt", "lowerBodyLongSkirt"} & on))
            ca = _one(["a backpack"] * ("carryingBackpack" in on) + ["a handbag or shoulder bag"] * ("carryingMessengerBag" in on)
                      + ["a suitcase or rolling bag"] * ("carryingLuggageCase" in on)
                      + ["another object"] * bool({"carryingPlasticBags", "carryingOther", "carryingFolder",
                                                   "carryingUmbrella", "carryingBabyBuggy"} & on)
                      + ["nothing"] * ("carryingNothing" in on))
            hw = _one(["a hat or cap"] * ("accessoryHat" in on) + ["a headscarf"] * ("accessoryKerchief" in on)
                      + ["none"] * ("accessoryNothing" in on))
            lab = {"upper_colour": up, "lower_colour": lo, "upper_type": ut, "lower_type": lt, "carry": ca, "headwear": hw}
            for f in files.get(pid, []):
                yield f"{sub}_{f.rsplit('.', 1)[0]}", os.path.join(d, f), {k: v for k, v in lab.items() if v}, "train"


def items(source, limit=0):
    xs = list({"pa100k": pa100k, "peta": peta}[source]())
    if not xs:
        raise SystemExit(f"no {source} images found under {storage.path('vdm', 'raw', source)}")
    random.Random(f"0-{source}").shuffle(xs)
    return xs[:limit] if limit else xs
