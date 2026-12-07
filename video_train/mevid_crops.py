"""MEVID outfit crops for description labels (Stage C, docs/harness-plan.md §4).

    python -m video_train.mevid_crops pick     # keep list: one crop per (outfit, camera), <= 6 cameras
    # then stream the two bbox tarballs through tar with that list (commands in the plan)
    python -m video_train.mevid_crops sheets   # one contact sheet per outfit, for labelling

Each kept crop is the middle frame of the longest tracklet of that outfit on that camera.
Everything lives under <DATA_ROOT>/vdm/raw/mevid/.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import re
import zipfile

from video_train import storage

NAME = re.compile(r"(\d{4})O(\d{3})C(\d{3})T(\d{3})F(\d{5})\.jpg")
MAX_CAMS = 6


def root() -> str:
    return storage.path("vdm", "raw", "mevid", root=storage.require_root())


def pick(args) -> None:
    zf = zipfile.ZipFile(os.path.join(root(), "mevid-v1-annotation-data.zip"))
    keep, outfits = [], {}
    for split in ("train", "test"):
        names = io.TextIOWrapper(zf.open(f"mevid-v1-annotation-data/{split}_name.txt")).read().split()
        tracks = collections.defaultdict(list)
        for n in names:
            p, o, c, t, _ = NAME.fullmatch(n).groups()
            tracks[(p, o, c, t)].append(n)
        by_outfit = collections.defaultdict(dict)  # (p, o) -> cam -> longest tracklet's frames
        for (p, o, c, t), frames in tracks.items():
            if len(frames) > len(by_outfit[(p, o)].get(c, [])):
                by_outfit[(p, o)][c] = sorted(frames)
        for (p, o), cams in sorted(by_outfit.items()):
            best = sorted(cams, key=lambda c: -len(cams[c]))[:MAX_CAMS]
            crops = [cams[c][len(cams[c]) // 2] for c in sorted(best)]
            outfits[f"{p}O{o}"] = {"person": p, "outfit": o, "split": split, "crops": crops}
            keep += [f"bbox_{split}/{p}/{n}" for n in crops]
    with open(os.path.join(root(), "keep.txt"), "w") as f:
        f.write("\n".join(keep) + "\n")
    with open(os.path.join(root(), "outfits.json"), "w") as f:
        json.dump(outfits, f, indent=1)
    print(f"{len(outfits)} outfits, {len(keep)} crops -> {root()}/keep.txt")


def sheets(args) -> None:
    from PIL import Image
    outfits = json.load(open(os.path.join(root(), "outfits.json")))
    out = os.path.join(root(), "sheets")
    os.makedirs(out, exist_ok=True)
    missing = 0
    for key, o in outfits.items():
        ims = []
        for n in o["crops"]:
            fp = os.path.join(root(), "crops", f"bbox_{o['split']}", o["person"], n)
            if not os.path.exists(fp):
                missing += 1
                continue
            im = Image.open(fp).convert("RGB")
            ims.append(im.resize((max(1, round(im.width * 256 / im.height)), 256)))
        if not ims:
            continue
        sheet = Image.new("RGB", (sum(i.width for i in ims) + 8 * (len(ims) - 1), 256), "white")
        x = 0
        for im in ims:
            sheet.paste(im, (x, 0))
            x += im.width + 8
        sheet.save(os.path.join(out, f"{key}.png"))
    print(f"{len(outfits)} outfits, {missing} crops missing -> {out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pick").set_defaults(fn=pick)
    sub.add_parser("sheets").set_defaults(fn=sheets)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
