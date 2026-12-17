"""SAM 2 object tracking: one object, seeded with a box, followed frame by frame.

Used where detector + ByteTrack identities break: following a bag back to the person who brought it,
following that person afterwards, and giving the model clips one consistent box. SAM 2.1 tiny on MPS
is ~0.7 s per frame (memory attention dominates), so frames are spent where the object moves.
"""
import cv2
import numpy as np
import torch

MODEL = "facebook/sam2.1-hiera-tiny"
KEEP = 16                       # frames of history SAM 2 reads (memory bank 7, object pointers 16)
_SAM = None


def _load():
    global _SAM
    if _SAM is None:
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        _SAM = (Sam2VideoModel.from_pretrained(MODEL).to(dev).eval(), Sam2VideoProcessor.from_pretrained(MODEL), dev)
    return _SAM


class Frames:
    """Random-ish access to one video: forward reads by grabbing, backward reads by seeking."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.pos = 0

    def at(self, t):
        f = int(round(t * self.fps))
        if not 0 <= f < self.n:
            return None
        if f < self.pos or f - self.pos > 10 * self.fps:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            self.pos = f
        while self.pos < f:
            self.cap.grab()
            self.pos += 1
        ok, im = self.cap.read()
        self.pos += 1
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if ok else None


class Tracker:
    """One SAM 2 streaming session for one object."""

    def __init__(self, frame, box):
        self.model, self.proc, self.dev = _load()
        self.s = self.proc.init_video_session(inference_device=self.dev, dtype=torch.float32)
        self.i = 0
        self.box = [float(v) for v in box]

    @torch.inference_mode()
    def step(self, frame):
        """Box of the object in ``frame`` (None if SAM 2 says it is not visible) and SAM 2's object score."""
        x = self.proc(images=frame, device=self.dev, return_tensors="pt")
        if self.i == 0:
            self.proc.add_inputs_to_inference_session(self.s, frame_idx=0, obj_ids=1, input_boxes=[[self.box]],
                                                      original_size=x.original_sizes[0])
        o = self.model(inference_session=self.s, frame=x.pixel_values[0], frame_idx=self.i)
        score = float(o.object_score_logits.flatten()[0])
        m = self.proc.post_process_masks([o.pred_masks], original_sizes=x.original_sizes)[0][0, 0].cpu().numpy()
        for k in [k for k in self.s.processed_frames if k < self.i]:   # streaming keeps every frame otherwise
            del self.s.processed_frames[k]
        for d in self.s.output_dict_per_obj.values():
            for k in [k for k in d["non_cond_frame_outputs"] if k < self.i - KEEP]:
                del d["non_cond_frame_outputs"][k]
        self.i += 1
        ys, xs = np.nonzero(m)
        if score <= 0 or not len(xs):
            return None, round(score, 2)
        return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], round(score, 2)


def track(path, t_seed, box, t_end, hz=5):
    """Follow ``box`` at ``t_seed`` to ``t_end`` (earlier = backwards in time) at ``hz``.

    Returns [(t, box or None, score)] in the order tracked."""
    v = Frames(path)
    n = int(abs(t_end - t_seed) * hz) + 1
    ts = [round(t_seed + np.sign(t_end - t_seed) * k / hz, 2) for k in range(n)]
    frames = {t: v.at(t) for t in sorted(ts)}
    tr, out = None, []
    for t in ts:
        if frames[t] is None:
            continue
        tr = tr or Tracker(frames[t], box)
        b, s = tr.step(frames[t])
        out.append((t, b, s))
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return out


def follow(path, t_seed, box, t_end, stop=None, fast=1.0, slow=4.0):
    """Follow forward from ``t_seed`` to ``t_end``: every ``fast`` s while the object moves or was just lost,
    every ``slow`` s once it has been still for three steps. ``stop(path so far)`` True ends early."""
    v, t, out, still = Frames(path), t_seed, [], 0
    tr = None
    while t <= t_end:
        im = v.at(t)
        if im is None:
            break
        tr = tr or Tracker(im, box)
        b, s = tr.step(im)
        if out and b and out[-1][1]:
            p = out[-1][1]
            moved = np.hypot((b[0] + b[2] - p[0] - p[2]) / 2, (b[1] + b[3] - p[1] - p[3]) / 2) > 0.1 * (b[3] - b[1])
            still = 0 if moved else still + 1
        else:
            still = 0
        out.append((round(t, 2), b, s))
        if stop and stop(out):
            break
        t += slow if still >= 3 else fast
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return out
