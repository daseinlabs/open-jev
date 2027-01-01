"""Does the video models' lead survive when their cutoff also never sees the task? Numbers only."""
import json, sys, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/.."]
from robot_yesno import cutoff
q = {r["qid"]: r for r in map(json.loads, open(H + "/../robot_yesno.jsonl"))}
P = {l.split()[0]: list(map(float, l.split()[1:])) for l in open(H + "/../../demo/robot_p_yes.txt")}
res = json.load(open(H + "/../../demo/robot_results.json")); y = np.array([r["success"] for r in res])
new = np.array([r["say"]["classifier_new"] for r in res]); ba = lambda s, i: ((s[i] == y[i])[y[i]].mean() + (s[i] == y[i])[~y[i]].mean()) / 2
S, N = np.flatnonzero(y), np.flatnonzero(~y); rng = np.random.default_rng(0)
bs = [np.r_[rng.choice(S, 48), rng.choice(N, 48)] for _ in range(4000)]
fit = [r for r in q.values() if r["part"] == "fit"]; print({t: sum(r["type"] == t for r in fit) for t in {r["type"] for r in q.values()}})
for n, k in (("base", 0), ("ours", 1)):
    c = {t: cutoff(np.array([P[r["qid"]][k] for r in fit if r["type"] != t]), np.array([r["success"] for r in fit if r["type"] != t])) for t in {r["task"] for r in res}}
    s = np.array([P[r["id"]][k] >= c[r["task"]] for r in res]); half = np.array([P[r["id"]][k] >= .5 for r in res])
    print(n, "cutoff from other tasks", round(ba(s, np.arange(96)), 3), "lead", np.percentile([ba(s, i) - ba(new, i) for i in bs], [2.5, 50, 97.5]).round(3), "| no labels, 0.5:", round(ba(half, np.arange(96)), 3))
