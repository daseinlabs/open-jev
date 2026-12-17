"""Harness CLI.

    python -m harness run                      # every indexed clip: still objects -> cases -> report.html
    python -m harness run --clip <MEVA clip>   # one clip (indexes it first if needed)
    python -m harness report                   # rebuild report.html from the case files

Footage, index, cases, clips and the report live under <DATA_ROOT>/harness/. Open report.html from
there in a browser (no server).
"""
import argparse
import json
import os
import time

from . import tools
from .pipe import root


def report():
    cases = tools.all_cases()
    tpl = open(os.path.join(os.path.dirname(__file__), "report.html")).read()
    out = root("report.html")
    with open(out, "w") as f:
        f.write(tpl.replace("__CASES__", json.dumps(cases).replace("</", "<\\/")))
    return out


def run(clips):
    from .investigate import run_clip
    from .pipe import index
    os.makedirs(root("cases"), exist_ok=True)
    t0 = time.time()
    for clip in clips:
        if not os.path.exists(root("index", f"{clip}.json")):
            index(argparse.Namespace(clip=clip))
        for f in os.listdir(root("cases")):
            if f.startswith(clip + "_"):
                os.remove(root("cases", f))
        run_clip(clip, tools.PB["unattended_s"])
        report()
    print(f"done in {(time.time() - t0) / 60:.0f} min; report: {report()}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run").add_argument("--clip", action="append")
    sub.add_parser("report")
    a = p.parse_args()
    if a.cmd == "report":
        print(report())
    else:
        clips = a.clip or sorted(f[:-5] for f in os.listdir(root("index")) if f.endswith(".json") and not f.startswith("._"))
        run(clips)


if __name__ == "__main__":
    main()
