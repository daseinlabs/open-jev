"""Facts about one still object, from pixels, the detector index and SAM 2 (no video model).

- presence: is the object at its spot at time t? Compare the spot's pixels with its look while still
  (normalised cross-correlation, so lighting changes don't matter). Times when a person box covers the
  spot say nothing. Gives when it arrived (or that it was there from the start) and when it was taken.
- owner: the person who brought it. SAM 2 follows the object backwards from just after it arrived; the
  person who moves with it is the owner. If it never moves (put down in one motion behind a body), the
  person covering it at that moment. If it was there from the start, the person who stays with it then.
- follow: SAM 2 follows the owner forward: when they leave it, for how long, where they go.
"""
import cv2
import numpy as np

from . import sam
from .pipe import FPS, _area, _inter

HZ = 2            # pixel samples per second
MATCH = 0.6       # correlation with the still look at or above this: the object is there
COVER = 0.2       # a person box covering this share of the spot hides it from the pixel check
GONE_S = 2        # in view and not matching this long: the object is not there
NEAR = 0.2        # a person's feet within this share of their height of the bag's base: with it
KEEP_S = 3        # with it this long (and not walking): they keep it / are back with it
SURE = 2.2        # SAM 2 object score (logit, p ~ 0.9) for a box to count when following a person


def sample(path, boxes):
    """One pass over the footage: times and a 24x24 grey patch per box, ``HZ`` per second."""
    cap, i, ts, out = cv2.VideoCapture(path), 0, [], [[] for _ in boxes]
    while True:
        if i % (FPS // HZ):
            if not cap.grab():
                break
        else:
            ok, f = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
            ts.append(i / FPS)
            for o, b in zip(out, boxes):
                x1, y1, x2, y2 = map(int, b)
                o.append(cv2.resize(g[y1:y2, x1:x2], (24, 24)))
        i += 1
    cap.release()
    return np.array(ts), [np.array(o) for o in out]


def persons(idx):
    """{t (0.1 s): [(track, box)]} for every person box in the index."""
    out = {}
    for k, v in idx["tracks"].items():
        if v["kind"] == "person":
            for b in v["boxes"]:
                out.setdefault(round(b[0], 1), []).append((k, b[1:5]))
    return out


def at(pb, t):
    return pb.get(round(round(t * 10) / 10, 1), [])


def _ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-6))


def presence(c, ts, patches, pb):
    """When the object arrived (None: there from the footage start) and was taken (None: never), plus the
    per-sample ``seen`` (in view and matching) and ``hidden`` (a person box covers it) arrays."""
    box = c["box"]
    hidden = np.array([max([_inter(box, b) / _area(box) for _, b in at(pb, t)] or [0]) >= COVER for t in ts])
    still = (ts >= c["still_from"]) & (ts <= c["last_seen"])
    ref = np.median(patches[still & ~hidden] if (still & ~hidden).sum() >= 3 else patches[still], axis=0)
    match = np.array([_ncc(p, ref) >= MATCH for p in patches])
    i0, need = int(np.searchsorted(ts, c["still_from"])), GONE_S * HZ

    def absent_run(ks):
        run = []
        for k in ks:
            if hidden[k]:
                continue
            run = run + [k] if not match[k] else []
            if len(run) >= need:
                return run
        return None
    back = absent_run(range(i0, -1, -1))
    arrived = None
    if back:
        k = back[0] + 1
        while k < i0 and not (match[k] and not hidden[k]):
            k += 1
        arrived = float(ts[k])
    fwd = absent_run(range(i0, len(ts)))
    taken = float(ts[fwd[0]]) if fwd else None
    return {"arrived": arrived, "taken": taken, "seen": match & ~hidden, "hidden": hidden}


def clear_window(ts, seen, t0, t1, length=4.0):
    """The ``length`` s window inside [t0, t1] where the object is seen most."""
    best, bt = -1, t0
    for t in np.arange(t0, max(t0, t1 - length) + 0.01, 0.5):
        n = seen[(ts >= t) & (ts <= t + length)].sum()
        if n > best:
            best, bt = n, t
    return round(float(bt), 1), round(float(bt) + length, 1)


def near(pbox, box):
    """A person is with the object when their box covers part of it, or the bottom edge of their box (where
    they stand or sit) is within NEAR of their height of its base: at it, not a step or more away."""
    dx = max(0.0, box[0] - pbox[2], pbox[0] - box[2])
    return (_inter(box, pbox) / _area(box) >= COVER
            or np.hypot(dx, pbox[3] - box[3]) <= NEAR * (pbox[3] - pbox[1]))


def carrier(path, c, t_obj, t_back, pb):
    """Who carried the object to (or away from) its spot: SAM 2 follows it from ``t_obj`` (object at its spot)
    towards ``t_back``; the person whose box moves the way it moves carries it. If it never leaves its spot
    (put down in one motion, or part of what a person wears), the person whose box covers it then.
    Returns {track, t, box, how} or None."""
    box, w = c["box"], c["box"][2] - c["box"][0]
    spot = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    path_ = sam.track(path, t_obj, box, t_back, hz=5)
    votes, pos = {}, {}
    for t, b, _ in path_:
        if b is None:
            continue
        m = pos[t] = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        if np.linalg.norm(m - spot) < 0.5 * w:
            continue                                    # still at its spot
        for k, p in at(pb, t):
            e = 0.25 * (p[2] - p[0])
            if p[0] - e <= m[0] <= p[2] + e and p[1] - e <= m[1] <= p[3] + e:
                votes.setdefault(k, []).append((t, p))
    movers = {}
    for k, v in votes.items():   # the carrier's box moves the way the object moves
        if len(v) < 2:
            continue
        (ta, pa), (tb, pz) = v[0], v[-1]
        db = pos[tb] - pos[ta]
        dp = np.array([(pz[0] + pz[2] - pa[0] - pa[2]) / 2, (pz[1] + pz[3] - pa[1] - pa[3]) / 2])
        if np.linalg.norm(db) > 0.25 * w and np.linalg.norm(db - dp) <= 0.5 * np.linalg.norm(db):
            movers[k] = v
    if movers:
        k = max(movers, key=lambda k: len(movers[k]))
        t, p = min(movers[k], key=lambda x: abs(x[0] - t_obj))   # the moment closest to the spot
        return {"track": k, "t": t, "box": p, "how": "carries it", "object_path": path_}
    lo, hi = sorted((t_obj, t_back))
    cover = [(_inter(box, p) / _area(box), t, k, p) for t in np.arange(lo, hi + 0.01, 0.1) for k, p in at(pb, t)]
    cover = [x for x in cover if x[0] >= 0.5]
    if cover:
        _, t, k, p = min(cover, key=lambda x: abs(x[1] - t_obj))
        return {"track": k, "t": round(float(t), 1), "box": p, "how": "holds it (covers it as it appears)",
                "object_path": path_}
    return None


def keepers(c, pb):
    """Who is with the object from the start: everyone with it for >= KEEP_S in its first 10 s who is not
    walking (box centre moves < half their height). Any of them may own it, so all are returned, the one
    whose box holds most of it first. [{track, t, box, how}]."""
    box, runs = c["box"], {}
    for t in np.arange(c["still_from"], c["still_from"] + 10, 0.1):
        for k, p in at(pb, t):
            if near(p, box):
                runs.setdefault(k, []).append((round(float(t), 1), p))
    out = []
    for k, v in runs.items():
        cs = np.array([[(p[0] + p[2]) / 2, (p[1] + p[3]) / 2] for _, p in v])
        h = np.median([p[3] - p[1] for _, p in v])
        if v[-1][0] - v[0][0] >= KEEP_S and np.ptp(cs, axis=0).max() < 0.5 * h:
            held = sum(_inter(box, p) / _area(box) for _, p in v)
            out.append((held, {"track": k, "t": v[0][0], "box": v[0][1], "how": "with it from the start"}))
    return [o for _, o in sorted(out, key=lambda x: -x[0])]


def _away(path, box, unattended_s):
    """Walk an owner path: (left_at, away_s, ever_left, abandoned). A box counts only when SAM 2 is sure
    (score >= SURE); being back with the object counts only after KEEP_S with it (walking past is not)."""
    left, back, away, ever, worst = None, None, 0.0, False, 0.0
    for t, b, sc in path:
        if b is not None and sc >= SURE and near(b, box):
            back = t if back is None else back
            if left is not None and t - back >= KEEP_S:
                left = None
        else:
            back = None
            if left is None:
                left, ever = t, True
        if left is not None:
            worst = max(worst, t - left)
    away = (path[-1][0] - left) if left is not None else 0.0
    return left, round(away, 1), ever, worst >= unattended_s


def follow_owner(path, c, owner, t_end, unattended_s):
    """SAM 2 follows the owner from ``owner['t']`` to ``t_end`` (stops once they have been away unattended_s).
    Returns {path, left_at, away_s, ever_left, abandoned}."""
    p = sam.follow(path, owner["t"], owner["box"], t_end, stop=lambda out: _away(out, c["box"], unattended_s)[3])
    left, away, ever, abandoned = _away(p, c["box"], unattended_s)
    return {"path": p, "left_at": left, "away_s": away, "ever_left": ever, "abandoned": abandoned}


def exit_route(path, owner_path, left_at, frame_w=1920, frame_h=1080):
    """Where the owner went after ``left_at``: SAM 2 at 4 per second for up to 15 s from their last box with
    the object. Returns {path, last_box, last_t, edge}."""
    before = [(t, b) for t, b, sc in owner_path if b is not None and sc >= SURE and t <= left_at]
    if not before:
        return None
    t0, b0 = before[-1]
    p = sam.track(path, t0, b0, t0 + 15, hz=4)
    seen = []
    for t, b, sc in p:   # until SAM 2 first loses them: after that it may pick up someone else
        if b is None or sc < SURE:
            break
        seen.append((t, b))
    t, b = seen[-1] if seen else (t0, b0)
    edge = ("left" if b[0] < 0.03 * frame_w else "right" if b[2] > 0.97 * frame_w else
            "top" if b[1] < 0.03 * frame_h else "bottom" if b[3] > 0.97 * frame_h else None)
    return {"path": seen, "last_box": b, "last_t": t, "edge": edge}


def boxes_around(path, t, box, before=3.0, after=3.0, hz=5):
    """SAM 2 boxes for one person over [t - before, t + after], seeded at t: one identity for a model clip."""
    back = sam.track(path, t, box, t - before, hz=hz)
    fwd = sam.track(path, t, box, t + after, hz=hz)
    return sorted({round(tt, 2): b for tt, b, _ in back + fwd if b is not None}.items())
