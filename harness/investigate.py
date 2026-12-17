"""The abandoned-bag playbook, automated (docs/harness-plan.md §1): one case per still object.

Per still object (PIPE ``candidates``):
  S1 is it a bag         T1 on the object over the window where it is most in view; "another object" -> FALSE_ALARM
  S2 when did it arrive  pixels (scene.presence): arrival time, or there from the start; when it was taken
  S3 who brought it      SAM 2 follows it back to the person who carried it (scene.carrier); from the start:
                         everyone sitting with it (scene.keepers), also when nobody is seen bringing it;
                         nobody -> ESCALATE low, owner not seen. An object there from the start at the spot of a
                         case in the previous clip of the camera is that case's object: noted there, no new case
  S4 did they leave it   SAM 2 follows them (scene.follow_owner): any of them never away >= unattended_s -> ATTENDED
  S5 evidence            T4 (how it got there), T5 (what the owner does with it), T6 (owner description),
                         the owner's route through the scene (where they went)
  S6 taken?              who took it (scene.carrier forward); same description as the owner -> RESOLVED, else high
"""
import cv2
import numpy as np

from . import scene, tools
from .pipe import SAME_OBJ, _area, _inter, candidates, footage, load_index

ATTRS = ("upper_colour", "upper_type", "lower_colour", "lower_type")


def _subject(c, name, boxes, **info):
    c["subjects"][name] = {"boxes": [[round(float(t), 2), *map(float, b)] for t, b in boxes], **info}


def _watch(c, *a, **k):
    """``tools.watch``; a clip that cannot be made (subject boxes too short) is recorded, not fatal."""
    try:
        return tools.watch(c, *a, **k)
    except tools.ToolError as err:
        return tools.entry(c, {"by": "skip", "template": a[2], "target": a[3], "note": str(err), "answer": None,
                               "confident": False})


def _describe(c, who, t0, t1):
    out = {}
    for a in ATTRS:
        e = _watch(c, t0, t1, "T6", who, {"attribute": a})
        out[a] = e["answer"] if e["confident"] else None
    return out


def _say(d):
    parts = [f"{d['upper_colour'] or '?'} {d['upper_type'] or 'top'}", f"{d['lower_colour'] or '?'} {d['lower_type'] or 'bottoms'}"]
    return ", ".join(parts)


def _same(a, b):
    """Two descriptions agree when every attribute both are sure of is the same (and they share at least two)."""
    both = [k for k in ATTRS if a.get(k) and b.get(k)]
    return len(both) >= 2 and all(a[k] == b[k] for k in both)


def _previous(clip):
    """Cases of the clip just before ``clip`` on the same camera (its end = this clip's start) whose object is
    still there at that clip's end: {case_id: case}. Follows continuations already recorded on a case."""
    d, t0, _, site, cam = clip.split(".")
    out = {}
    for case in tools.all_cases():
        seen = [{"clip": case["clip"], "taken": case["facts"]["taken"]}] + [
            x for x in case.get("continues_in", []) if x["clip"] < clip]   # a re-run clip replaces its own note
        last = seen[-1]
        pd, _, pend, psite, pcam = last["clip"].split(".")
        if (pd, pend, psite, pcam) == (d, t0, site, cam) and last["taken"] is None:
            out[case["case_id"]] = case
    return out


def investigate(clip, c, ts, patches, pb, unattended_s, frame_wh, prev=None):
    """One case for still object ``c``, or None when it is the object of a case in the previous clip (there
    from the start at the same spot): that case gets a ``continues_in`` note instead of a duplicate case."""
    path = footage(clip)
    case = {"case_id": f"{clip}_{c['id']}", "clip": clip, "cam": clip.rsplit(".", 1)[1], "object": c,
            "subjects": {}, "facts": {}, "timeline": [], "clips": [], "decision": None}
    f = case["facts"]
    pres = scene.presence(c, ts, patches, pb)
    f.update(arrived=pres["arrived"], taken=pres["taken"], there_from_start=pres["arrived"] is None)
    if pres["arrived"] is None:
        for p in (prev or {}).values():
            b = p["object"]["box"]
            if _inter(c["box"], b) >= SAME_OBJ * min(_area(c["box"]), _area(b)):
                p["continues_in"] = [x for x in p.get("continues_in", []) if x["clip"] != clip] + [
                    {"clip": clip, "id": c["id"], "taken": pres["taken"]}]
                tools.save(p)
                return None
    end = pres["taken"] or float(ts[-1])
    _subject(case, "bag", [(0.0, c["box"]), (float(ts[-1]), c["box"])])

    # S1
    w0, w1 = scene.clear_window(ts, pres["seen"], c["still_from"], end)
    e = tools.watch(case, w0, w1, "T1", "bag")
    if e["answer"] == "another object" and e["confident"]:
        tools.decide(case, "FALSE_ALARM", "none", f"Not a bag: the model sees another object ({e['probs']['another object']:.2f}).")
        return case
    not_sure = "" if e["confident"] else f" The model is not sure it is a bag (bag {e['probs']['a bag or luggage']:.2f})."

    # S2, S3
    if pres["arrived"] is not None:
        after = [t for t, s in zip(ts, pres["seen"]) if s and pres["arrived"] + 1 <= t <= pres["arrived"] + 10]
        o = scene.carrier(path, c, after[0] if after else pres["arrived"] + 1, pres["arrived"] - 6, pb)
        owners = [o] if o else [dict(k, how="with it when it appears") for k in scene.keepers(c, pb)]
    else:
        owners = scene.keepers(c, pb)   # any of them may own it: left only when all have left
    if not owners:
        when = (f"It appears at {pres['arrived']:.0f} s but nobody is seen bringing it" if pres["arrived"] is not None
                else "It is there from the start of the footage and nobody stays with it")
        tools.decide(case, "ESCALATE", "low", f"Still object on {case['cam']} from {c['still_from']:.0f} s. {when}, "
                                              f"so the owner is not on this camera.{not_sure}")
        return case

    # S4
    follows = []
    for owner in owners:
        fo = scene.follow_owner(path, c, owner, end, unattended_s)
        follows.append(fo)
        if not fo["abandoned"]:
            what = "stays with it" if not fo["ever_left"] else "steps away but comes back"
            who = ("A person with it from the start" if pres["arrived"] is None else "A person with it when it appears"
                   if owner["how"] == "with it when it appears" else "The person who brought it")
            tools.decide(case, "ATTENDED", "none", f"{who} ({owner['how']}, detector track {owner['track']}) {what} "
                                                   f"until {fo['path'][-1][0]:.0f} s.")
            return case
    owner, fo = owners[0], follows[0]
    f["owner"] = {k: owner[k] for k in ("track", "t", "box", "how")}
    f.update(owner_left_at=fo["left_at"], owner_away_s=fo["away_s"], people_with_it_at_start=len(owners)
             if pres["arrived"] is None else None)

    # S5
    t = owner["t"]
    _subject(case, "owner", scene.boxes_around(path, t, owner["box"]))
    if pres["arrived"] is not None:
        _watch(case, pres["arrived"] - 6, pres["arrived"] + 2, "T4", "bag")
        _watch(case, t - 2, t + 2, "T5", "owner")
    desc = _describe(case, "owner", t - 2, t + 2)
    route = scene.exit_route(path, fo["path"], fo["left_at"], *frame_wh)
    if route:
        seen = route["path"]
        _subject(case, "owner_route", seen, note="SAM 2 from the moment they leave the bag")
        if len(seen) > 1 and seen[-1][0] - seen[0][0] >= 1:
            tools.show(case, seen[0][0], seen[-1][0], "owner_route", "scene", "where the owner goes")
    f.update(owner_description=desc, owner_exit=route and {"t": route["last_t"], "edge": route["edge"]})
    went = (f"leaves the camera at the {route['edge']} edge at {route['last_t']:.0f} s" if route and route["edge"]
            else f"is last seen at {route['last_t']:.0f} s" if route else "is lost")
    who = (f"The person with it when it appears at {pres['arrived']:.0f} s" if owner["how"] == "with it when it appears"
           else f"The person who brought it at {pres['arrived']:.0f} s" if pres["arrived"] is not None
           else f"Everyone with it at the start ({len(owners)}) leaves it; the one holding it most")
    story = f"{who} ({_say(desc)}) walks away at {fo['left_at']:.0f} s and {went}."

    # S6
    if pres["taken"] is not None:
        last = [tt for tt, s in zip(ts, pres["seen"]) if s and tt < pres["taken"]]
        taker = scene.carrier(path, c, last[-1] if last else pres["taken"] - 1, pres["taken"] + 6, pb)
        if taker:
            _subject(case, "taker", scene.boxes_around(path, taker["t"], taker["box"]))
            f["taker"] = {k: taker[k] for k in ("track", "t", "box", "how")}
            _watch(case, taker["t"] - 2, taker["t"] + 2, "T5", "taker")
            tdesc = _describe(case, "taker", taker["t"] - 2, taker["t"] + 2)
            f["taker_description"] = tdesc
            if _same(desc, tdesc):
                tools.decide(case, "RESOLVED_OWNER_RETURNED", "none",
                             f"{story} Someone matching the owner ({_say(tdesc)}) takes it at {pres['taken']:.0f} s.")
            else:
                tools.decide(case, "ESCALATE", "high",
                             f"{story} Someone who does not match the owner ({_say(tdesc)}) takes it at "
                             f"{pres['taken']:.0f} s.{not_sure}")
            return case
        tools.decide(case, "ESCALATE", "medium",
                     f"{story} It is taken at {pres['taken']:.0f} s, but nobody is seen taking it.{not_sure}")
        return case
    tools.decide(case, "ESCALATE", "medium",
                 f"{story} The bag is left alone for {fo['away_s']:.0f}+ s on {case['cam']}.{not_sure}")
    return case


def run_clip(clip, unattended_s, log=print):
    idx = load_index(clip)
    on_person = []
    cands = candidates(idx, on_person)
    log(f"{clip}: {len(cands)} still object(s); {len(on_person)} on a person, not cases "
        f"({', '.join(c['id'] for c in on_person) or '-'})")
    if not cands:
        return []
    cap = cv2.VideoCapture(footage(clip))
    wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    ts, patches = scene.sample(footage(clip), [c["box"] for c in cands])
    pb = scene.persons(idx)
    prev, out = _previous(clip), []
    for c, p in zip(cands, patches):
        case = investigate(clip, c, ts, np.asarray(p), pb, unattended_s, wh, prev)
        if case is None:
            log(f"  {c['id']}: same object as a case in the previous clip, noted there")
            continue
        tools.save(case)
        d = case["decision"]
        log(f"  {c['id']}: {d['status']} {d['risk']} - {d['summary']}")
        out.append(case)
    return out
