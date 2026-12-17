"""Case store and the video model tool (docs/harness-plan.md §2).

A case is one still object on one camera: ``cases/<case_id>.json``. Subjects (``bag``, ``owner``,
``taker``) carry their own boxes ``[[t, x1, y1, x2, y2], ...]`` (SAM 2 for people, the still box for
the object), so every clip of a subject shows the same person or object.
"""
import json
import os
import time

import yaml

from video_train import storage

from .pipe import FPS, footage, root

PLAYBOOK = os.path.join(os.path.dirname(__file__), "playbooks", "abandoned_bag.yaml")
ADAPTER = storage.path("vdm", "checkpoints", "stageC_ep1")
FRAMES, TOKENS = 16, 192            # Stage C trains every template at 16 frames
STATUSES = ("FALSE_ALARM", "ATTENDED", "RESOLVED_OWNER_RETURNED", "ESCALATE")
PB = yaml.safe_load(open(PLAYBOOK))


class ToolError(Exception):
    pass


# ------------------------------------------------------------------ cases
def _path(case_id):
    return root("cases", f"{case_id}.json")


def load(case_id):
    with storage.drive_guard():
        return json.load(open(_path(case_id)))


def save(case):
    os.makedirs(root("cases"), exist_ok=True)
    p = _path(case["case_id"])
    with storage.drive_guard(), open(p + ".tmp", "w") as f:
        json.dump(case, f, indent=1)
    os.replace(p + ".tmp", p)


def all_cases():
    d = root("cases")
    return [json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d) if os.path.isdir(d) else [])
            if f.endswith(".json") and not f.startswith("._")]


def entry(c, e):
    e = {"entry_id": f"e{len(c['timeline']) + 1}", **e}
    c["timeline"].append(e)
    return e


# ------------------------------------------------------------------ clips and the model
_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        from video_train.adapters import install_adapter
        from video_train.vdm_eval import Qwen
        q = Qwen(TOKENS)
        install_adapter(q.model, "video", ADAPTER)
        _MODEL = q
    return _MODEL


def _question(template, slots):
    from video_train.cctv_data import question
    if template not in PB["templates"]:
        raise ToolError(f"unknown template {template}")
    if template == "T6" and slots.get("attribute") not in PB["templates"]["T6"]["attributes"]:
        raise ToolError(f"T6 needs slots.attribute in {list(PB['templates']['T6']['attributes'])}")
    return question(PB, template, slots)


def _render(c, t0, t1, target, view):
    """Render ``target``'s boxes over [t0, t1] (cut to the time its boxes cover) and register the clip."""
    from video_train.box_render import render
    bx = c["subjects"][target]["boxes"]
    t0, t1 = max(t0, bx[0][0]), min(t1, bx[-1][0])
    if t1 - t0 < 1:
        raise ToolError(f"{target} has boxes for under 1 s of {t0}-{t1} s")
    boxes = {int(round(b[0] * FPS)): tuple(b[1:5]) for b in bx}
    n = len(c["clips"]) + 1
    d = root("clips", c["case_id"])
    os.makedirs(d, exist_ok=True)
    media = os.path.join(d, f"{n}.mp4")
    t_r = time.perf_counter()
    info = render(footage(c["clip"]), int(t0 * FPS), int(t1 * FPS), boxes, media, view)
    clip = {"clip_id": f"clip:{c['case_id']}:{n}", "file": f"clips/{c['case_id']}/{n}.mp4", "t0": t0, "t1": t1,
            "target": target, "view": view, "render_s": round(time.perf_counter() - t_r, 2), **info}
    c["clips"].append(clip)
    return clip, media


def watch(c, t0, t1, template, target, slots=None):
    """Our video model on the boxed ``target`` over [t0, t1] s: probabilities per option (a timeline entry)."""
    from openjev.video import load_video
    from video_train.adapters import adapter_scope
    text, opts = _question(template, slots or {})
    clip, media = _render(c, t0, t1, target, PB["templates"][template]["view"])
    t_d = time.perf_counter()
    video = load_video(media, n_frames=FRAMES)
    decode_s = time.perf_counter() - t_d
    q = _model()
    r = {"source": "cctv", "question": text, "options": opts, "answer_id": 0}
    t_m = time.perf_counter()
    with adapter_scope("video"):
        q.start(video, r)
        p = q.score(r)["probs"]
    import mlx.core as mx
    q.pre = q.video = None
    mx.clear_cache()   # MLX keeps every freed buffer otherwise; with SAM 2 on MPS the Mac runs out of memory
    probs = {o: round(float(x), 3) for o, x in zip(opts, p)}
    top = max(probs, key=probs.get)
    return entry(c, {"by": "watch", "t0": clip["t0"], "t1": clip["t1"], "target": target, "template": template,
                     "slots": slots or {}, "question": text, "answer": top, "probs": probs,
                     "confident": top != "unclear" and probs[top] >= PB["tau"], "clip_id": clip["clip_id"],
                     "model_s": round(time.perf_counter() - t_m, 2), "decode_s": round(decode_s, 2)})


def show(c, t0, t1, target, view, note):
    """A clip for the operator only (no model call): e.g. the owner's route through the whole scene."""
    clip, _ = _render(c, t0, t1, target, view)
    return entry(c, {"by": "show", "t0": clip["t0"], "t1": clip["t1"], "target": target, "note": note,
                     "clip_id": clip["clip_id"]})


def decide(c, status, risk, summary):
    if status not in STATUSES:
        raise ToolError(f"status must be one of {STATUSES}")
    c["decision"] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": status, "risk": risk, "summary": summary}
    return c["decision"]
