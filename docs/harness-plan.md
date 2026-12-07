# CCTV investigation harness plan

Running record for the `harness` branch. Same rules as `docs/video-decision-model-plan.md`:
design fixed before results, decisions dated, newest decision wins. The video model is the
fine-tuned Qwen3-VL-4B with the `stageB_ep1` LoRA adapter (that plan, "Stage B").

## Goal

A harness that investigates CCTV incidents with our video model as a tool, and a Stage C
fine-tune that makes the model good at the harness's questions.

- Playbook 1: unattended / abandoned bag at an airport. Playbook 2 (later): missing child in a park.
- Release: demos and a non-commercial Hugging Face release only (never sold). **Public demos
  never show clips from research-only datasets.**
- Footage never leaves the machine. The investigator reads text only.

## Architecture (decided 2026-12-01, not reopened here)

| layer | what | decides |
|---|---|---|
| PIPE | open-source detection, tracking, re-ID, static-object trigger, index (always on) | who and where |
| CODE (harness) | camera map, clock sync, case file, time search, walking-time and same-moment rules, candidates, playbook rules | what is possible |
| VLM (our model) | `watch()`: calibrated probabilities over a template's options, about the boxed target only | what happened |
| INVESTIGATOR | a Claude Code session (no Claude API yet), text only, calls the CLI | what to ask next, resolve / escalate |
| HUMAN | one-tap identity confirmation, acts on alerts, operator page | final authority |

No two-video comparison in the VLM in v1: identity = tracker + re-ID + walking-time rules +
distinguishing questions + human tap.

---

## 1. Abandoned-bag playbook

### Worked example (design target)

PIPE flags a bag stationary 90 s at gate cam 31 → time search finds when it appeared → VLM "how
did the bag arrive?", "what does the boxed person do?" → owner's track leaves cam 31 → candidate
sightings on neighbouring cams → VLM description match on each, wrong one dropped → VLM "enters
toilets vs passes by" → investigator sets LOW RISK PENDING, condition "owner returns within 10
min" → owner returns (VLM confirms, case closed) or goes landside through a one-way checkpoint
(investigator escalates with timeline and clips).

### Stages

| stage | goal | templates | code / PIPE |
|---|---|---|---|
| S0 trigger | bag static ≥ 90 s, no person track within the attended radius for ≥ 60 s | – | PIPE static-object trigger writes `cases/pending/<id>.json` |
| S1 confirm | is it a bag, is anyone with it | T1 | attended = a person track within 2 bag widths (code) |
| S2 appearance | when did the bag appear | T3 (fast) | `timesearch` (binary search) |
| S3 owner | who brought it, what they did | T4, T5 | owner = person track overlapping the bag box at the appearance time; walks away / stays = owner's track distance to the bag over time (code) |
| S4 describe | owner's description, fixed vocabulary | T6 | stored on the subject; used by T7 later |
| S5 follow | where the owner went | T7, T8, T9 | `candidates` on neighbour cams within walking-time windows; human tap if ≥ 2 survive |
| S6 condition | wait for return / timeout | T5 (picks it up) | `condition set`; harness re-queues the case on a sighting at the bag or expiry |
| S7 decide | resolve or escalate, write alert | – | `decide` |

### Question templates (v1, 2026-12-01)

The source of truth is `harness/playbooks/abandoned_bag.yaml`; this table mirrors it. Every
template ends with `unclear`. Slots are filled only from the camera map or the vocabularies,
never free text, so Stage C generates the same questions. `view`: `target` = a crop 3× the
target's largest box, at least 336 px high, 4:3 (a 40 px person keeps enough vision tokens);
`scene` = the whole frame. Stage C v1 trains every template at the eval's 16 frames; the
2-4 frame fast mode for T1/T3/T6/T7 is measured later, not trained.

| id | question (boxed target) | options | view | trained from (v1) |
|---|---|---|---|---|
| T1 object_kind | What is the boxed object? | a bag or luggage · another object · unclear | target | MEVA object types (bag / other) |
| T3 bag_present | Is there a bag inside the box? | a bag is there · no bag is there · unclear | target | MEVA: the bag's spot before / after put-down and pick-up |
| T4 bag_arrival | How does the bag inside the box get there? | a person puts it down · it is already there from the start · a person drops it or it falls · it is pushed or rolled there · unclear | target | MEVA: put-down / before pick-up (the last two options have no data) |
| T5 person_with_bag | What does the boxed person do with the bag or object they handle? | puts it down · picks it up · hands it to another person · keeps carrying it · unclear | target | MEVA put down / pick up / transfer (giver) / carry |
| T6 describe_person | Which best describes the boxed person's {attribute_text}? | vocabulary of that attribute + unclear | target | MEVID (Claude's labels), PA-100K, PETA |
| T7 description_match | Does the boxed person match this description: {upper_colour} {upper_type}, {lower_colour} {lower_type}, carrying {carry}? | matches · does not match · unclear | target | same; negatives swap one attribute |
| T8 person_place | What does the boxed person do at {zone}? | goes in through {zone} · comes out through {zone} · unclear | scene | MEVA exits / enters scene through structure (`{zone}` = "the doorway") |
| T9 person_person | Does the boxed person interact with another person? | hands over an object · receives an object · talks with someone without an exchange · no interaction with another person · unclear | target | MEVA transfer (giver / receiver), talks to person, alone texting / phoning / reading / sitting down |

Retired (2026-12-01): T2 bag_attended and T10 return_to_bag. MEVA boxes exist only during an
annotated activity (a put-down person has a box for ~0.5 s), so "walks away", "stays" and
"comes back" have no labels; they are PIPE track geometry (code), and the VLM confirms the action
(T5). T8's "passes by" is likewise code (the track continues past the zone).

Vocabularies (no gender, ethnicity or age except child/adult, which playbook 2 needs):
- colour: black · white · grey · red · blue · green · yellow or orange · brown or beige · pink or purple · patterned or multi-colour.
- `upper_type`: t-shirt or short sleeves · long sleeves or jumper · jacket or coat. `lower_type`: trousers · shorts · skirt or dress.
- `carry`: nothing · a backpack · a handbag or shoulder bag · a suitcase or rolling bag · another object.
- `headwear`: none · a hat or cap · a hood · a headscarf.

### Decision rules

The investigator uses an answer only if its top option is not `unclear` and its calibrated
probability is ≥ **τ = 0.80** (fixed per template from the dev calibration in §5). Otherwise it
may re-ask once with another window or camera; still below τ → the step counts as `unclear`.

| rule | when | action |
|---|---|---|
| R1 not a bag | T1 = another object | close `FALSE_ALARM` |
| R2 attended | a person stays within 2 bag widths (code) and is not the owner leaving after T5 = puts it down | close `ATTENDED` |
| R3 no owner | T4 = already there and timesearch hits the start of retained footage, or no person track at the appearance time | `ESCALATE` medium ("owner unknown") |
| R4 handover | T5 = hands it to another person | the receiver becomes the new owner subject; continue S4 |
| R5 candidate filter | T7 = does not match | drop the candidate; matches → keep; ≥ 2 kept after a distinguishing T6 → human tap |
| R6 low-risk place | owner enters toilets, shop, café, seating (T8, zone kinds `facility`) | `LOW_RISK_PENDING`, condition: owner back at the bag within 10 min (toilets) / 15 min (shop, café) |
| R7 return | owner sighting back at the bag (code) and T5 = picks it up | close `RESOLVED_OWNER_RETURNED` |
| R8 one-way exit | owner crosses an edge marked `one_way` towards landside / exit | `ESCALATE` high immediately |
| R9 lost | no candidate survives within the walking window + 60 s slack on any neighbour | `ESCALATE` medium ("owner lost") |
| R10 expiry | a condition expires | `ESCALATE` medium |
| R11 bag moved | T5 = picks it up on a person who is not the owner | `ESCALATE` high ("bag taken by non-owner") |

Hard limits (code, not investigator): ≤ 40 `watch` calls per case, ≤ 3 open candidate
branches, every `decide` cites the timeline entries it rests on.

---

## 2. Tool interfaces, CLI and case queue

All tools are plain Python functions in `harness/` returning JSON-serialisable dicts. The CLI is
a thin wrapper: `python -m harness <tool> ...` prints the same dict as JSON. Later the same
functions are registered as API tools or an MCP server without change.

### Text-only rule

- Tool outputs carry **clip ids** (`clip:<case>:<n>`), never paths. The clip registry
  (`<case dir>/clips.jsonl`: id → camera, times, target, render settings, media path) is read by
  the harness and the operator page only.
- The skill tells the session never to open images or video.
- Enforced too by Claude Code permission rules in the repo's `.claude/settings.json` (applied 2026-12-01): deny
  `Read` on video / image files (mp4, avi, mov, mkv, jpg, jpeg, png, webp) and on
  `<DATA_ROOT>/harness/`. Shell commands are not covered by these rules; the skill forbids them.

### Tools

```
case_list(status="pending") -> [{case_id, playbook, created, trigger_summary}]
case_claim(case_id) -> case            # atomic rename pending/ → active/
case_show(case_id) -> case             # full case file (schema below)

timesearch(case_id, cam, target, template="T3", t_lo, t_hi, want="first_present",
           tol_s=2) -> {t_found, steps:[{t, answer, p}], clip_ids, entry_id}
    # binary search over [t_lo, t_hi] with the fast template; stops at tol_s or 12 steps;
    # every step becomes a timeline entry.

watch(case_id, cam, t0, t1, template, target, slots={}, frames=None)
   -> {entry_id, clip_id, template, answer, probs:{option: p}, confident: bool,
       timestamp: float|None, model_s, decode_s}
    # target = {"track": "c31:t0412"} or {"box": [x,y,w,h], "t": ...} (static object);
    # the box is drawn on every frame from the tracker; question text comes only from the
    # template + slots; model_s = compute only, decode_s reported apart.

candidates(case_id, subject, from_cam, t_leave, max_n=5)
   -> [{cand_id, cam, track, t_first, walk_ok: bool, reid_sim, same_moment_conflict: bool}]
    # neighbours from the camera map, window [t_leave + walk_min, t_leave + walk_max + slack],
    # ranked by re-ID similarity; drops tracks that conflict with a confirmed sighting at the
    # same moment elsewhere.

track_show(case_id, track) -> {cam, t_first, t_last, zones:[{zone, t_in, t_out}], exit_zone}
map_show(cam) -> {zones, neighbours:[{cam, via_zone, walk_s:[min,max], one_way}]}

subject_set(case_id, subject, track|cand_id, role)     # owner, receiver, ...
condition_set(case_id, kind="returns_to", subject, place, within_s) -> {condition_id, expires}
human_ask(case_id, question, cand_ids) -> {request_id}   # case → waiting/ until answered
decide(case_id, status, risk, summary, evidence_entries:[...]) -> {alert_id}
```

Statuses: `FALSE_ALARM`, `ATTENDED`, `RESOLVED_OWNER_RETURNED`, `LOW_RISK_PENDING`,
`ESCALATE` (risk low / medium / high).

### Case file (`cases/<state>/<case_id>.json`)

```json
{
  "case_id": "2026-12-01T14-03-11_c31_bag07",
  "playbook": "abandoned_bag@1",
  "site": "airport_demo",
  "status": "active",
  "trigger": {"kind": "static_object", "cam": "c31", "track": "c31:o0007",
              "box": [812, 540, 64, 58], "static_since": "2026-12-01T14:01:41Z", "static_s": 90},
  "subjects": {"bag": {"tracks": ["c31:o0007"]},
               "owner": {"tracks": ["c31:t0412", "c27:t0090"],
                         "description": {"upper": "red", "lower": "black", "carry": "backpack"}}},
  "timeline": [
    {"entry_id": "e12", "time": "2026-12-01T13:58:02Z", "cam": "c31", "subject": "owner",
     "template": "T5", "slots": {}, "answer": "puts it down and walks away",
     "probs": {"puts it down and walks away": 0.91, "...": 0.03, "unclear": 0.02},
     "confident": true, "clip_id": "clip:2026-12-01T14-03-11_c31_bag07:7", "by": "watch"}
  ],
  "candidates": [{"cand_id": "k3", "cam": "c27", "track": "c27:t0090", "state": "kept"}],
  "conditions": [{"condition_id": "q1", "kind": "returns_to", "subject": "owner",
                  "place": "c31:bag", "expires": "2026-12-01T14:20:00Z", "state": "open"}],
  "decisions": [{"time": "...", "status": "LOW_RISK_PENDING", "risk": "low",
                 "summary": "...", "evidence_entries": ["e12", "e15", "e19"]}],
  "human": [],
  "limits": {"watch_calls": 11}
}
```

### Camera map (`harness/sites/<site>.yaml`)

```yaml
site: airport_demo
clock: {reference: ntp, cams: {c31: {offset_s: 0.0}, c27: {offset_s: -1.2}}}
cameras:
  c31:
    kind: eo            # eo | ir | fisheye
    zones:
      gate_31_seating: {kind: seating, polygon: [[x,y], ...]}
      corridor_west:   {kind: exit,    polygon: [...]}
    neighbours:
      - {cam: c27, from_zone: corridor_west, to_zone: corridor_east, walk_s: [20, 60]}
      - {cam: c40, from_zone: corridor_west, to_zone: checkpoint_in, walk_s: [60, 180],
         one_way: true, side: landside}
  c27:
    zones:
      toilets_m: {kind: facility, polygon: [...]}
```

Zone polygons are in image coordinates; `track_show` reports zone entries from track feet
points. For MEVA (§4) the clock offsets come from its clip time table and the camera models from
its KRTD files.

### Case queue and the Claude Code investigator

```
cases/pending/   PIPE trigger writes here
cases/active/    claimed by a session (atomic rename)
cases/waiting/   open condition or human request; the harness moves it back to pending/
                 when a matching sighting, a human answer or an expiry arrives
cases/closed/
```

- The investigator is a Claude Code session started in the repo. Its instructions are a repo
  skill, `.claude/skills/cctv-investigate/SKILL.md`: loop = `case list` → `case claim` → follow
  the playbook → `decide` → next case; never open media; cite entry ids in every decision.
- Templates, slots, vocabularies, thresholds and rules live in one machine-readable file,
  `harness/playbooks/abandoned_bag.yaml`, read by the CLI (rejects unknown templates or slot
  values), by the skill (rendered into it) and by the Stage C question generator.
- Operator page: one static HTML page served locally that reads the case files and clip
  registry: timeline, decisions, evidence clips (with box overlay), human-tap buttons that call
  `human_answer`.

---

## 3. PIPE components

We integrate, we don't train. Licence checked 2026-12-01 (repo pages / GitHub API).

| role | choice | licence | why / note |
|---|---|---|---|
| person + bag detection | **RT-DETRv2** (COCO weights; classes person, backpack, handbag, suitcase), via `transformers` — decided 2026-12-01 | Apache-2.0 | runs on MPS through a library we already use; Ultralytics YOLO is AGPL-3.0 (fine for a non-commercial open release, but it binds the whole served harness). YOLOX (Apache-2.0) is the YOLO-family fallback. D-FINE (Apache-2.0) only with COCO-only checkpoints: its Objects365 checkpoints carry Objects365 terms. |
| open-vocabulary check (optional) | OWLv2 base | Apache-2.0 (model card says research output) | only if COCO's bag classes miss airport luggage types in testing |
| tracking (in camera) | **ByteTrack** (reference code or `supervision`'s implementation) | MIT | BoT-SORT (MIT) if camera motion / ID switches need it. BoxMOT is AGPL-3.0: not used. |
| re-ID embeddings | **OSNet-AIN x1.0** from torchreid, MSMT17 weights | code MIT; MSMT17 is research-only | not Duke weights (DukeMTMC withdrawn). Re-ID accuracy measured on MEVID test (CC BY) before use. |
| static-object trigger | code: bag track whose box centre moves < 5% of its size for ≥ 90 s and no person track within 2 box-widths for ≥ 60 s | ours | |
| index | SQLite (tracks, zones, times) + NumPy embedding matrix per camera-hour | – | cosine search is enough at demo scale |

Open: COCO class ids for backpack / handbag / suitcase are read from the model config at
integration, not hard-coded.

---

## 4. Stage C data plan

### Recipe (decided)

Continue from `stageB_ep1` (not a new LoRA from the base model). Mix ~80% CCTV, ~15% Stage A
replay, ~5% Stage B replay; Stage B recipe: half LR (5e-5), one pass, rank 8 / alpha 16, dev
curve on CCTV + Stage A + Stage B sets.

### Datasets checked (2026-12-01)

| dataset | licence | size | labels useful here | download | use |
|---|---|---|---|---|---|
| **MEVA KF1** (Muscatatuck, 29 cameras, EO + IR pairs) | **CC BY 4.0** (Kitware / IARPA), attribution text required | ~328 h, 470-516 GB ground video in 5-min clips (~112 MB each); ~184 h annotated | 37 activities incl. `person_abandons_package`, `person_puts_down_object`, `person_picks_up_object`, `person_transfers_object`, `hand_interacts_with_person`, `person_enters/exits_scene_through_structure`, `person_opens_facility_door`, `person_carries_heavy_object`, `person_talks_to_person`, `person_sits_down`, vehicle activities; per-frame boxes (`geom.yml`) for actors; clip time table (clock sync) and camera models | public S3 `mevadata-public-01` (no sign-in); annotations `gitlab.kitware.com/meva/meva-data-repo` | main CCTV source; held-out cameras for eval; **public demos allowed** (CC BY) |
| **MEVID** (from MEVA) | CC BY 4.0 | 158 identities, 598 outfits, 8,092 tracklets, 33 views; bbox packages 30.5 GB train + 13 GB test | identity and outfit across cameras | same S3 bucket, `mevid-annotations/` | re-ID test for PIPE; box-test pairs; outfit → description labels (see below) |
| **VIRAT Ground 2.0** (11 scenes, 1080p/720p, ~8.5 h) | usage agreement: research **and** commercial use allowed; **no distribution to third parties**, except "a few video frames or short video clips in scientific publications or lectures" | GB total not published | 12 events: loading / unloading vehicle, open / close trunk, get in / out of vehicle, gesturing, carrying, running, entering / exiting facility; full tracks with boxes | data.kitware.com (zip per camera since 2025); annotations snapshot in the MEVA S3 bucket (`viratannotations.snapshot.23jul2025.zip`, 183 MB) | training only; **not in public demos**; not uploaded to Kaggle (a third party) |
| **PA-100K** | CC BY 4.0 | 100k pedestrian crops, 598 scenes | 26 attributes: clothing type, bags, hat, glasses, orientation; **no colours** | Google Drive / Baidu from HydraPlus-Net repo | T6/T7 types and `carry` |
| **PETA** | research only, non-commercial | 19k crops, 61 binary + 4 multi-class attributes | **upper / lower colours** | Dropbox / FTP from the CUHK page | T6/T7 colours (non-commercial release is fine; never shown in demos) |
| RAP v2 | not verified (official site has a broken certificate) | – | colours, many attributes | – | not used until its terms are read |
| UPAR | CC BY-NC-SA 3.0 (annotations only; sources keep their terms) | unifies PA-100K, PETA, RAP2, Market-1501 | 40 binary attributes | GitHub | not used (adds nothing over PA-100K + PETA, and inherits Market-1501's unknown licence) |

### MEVA counts (2026-12-01, `kitware` + `kitware-meva-training` annotations)

2,212 annotated 5-min clips (~184 h) on 28 cameras. Counted from the `activities.yml` files
(blob-less clone of the annotation repo, scratchpad only). Median length in seconds.

| activity | instances | clips | cameras | median s | templates |
|---|---:|---:|---:|---:|---|
| person_talks_to_person | 6,705 | 962 | 24 | 19.1 | T9 |
| person_exits_scene_through_structure | 5,421 | 748 | 23 | 1.9 | T8 |
| person_enters_scene_through_structure | 5,348 | 728 | 23 | 1.9 | T8 |
| person_picks_up_object | 4,934 | 387 | 22 | 0.6 | T10, T3 |
| person_puts_down_object | 4,517 | 363 | 22 | 0.6 | T4, T5, T3 |
| person_carries_heavy_object | 2,633 | 255 | 24 | 4.4 | T5 (keeps carrying) |
| person_opens_facility_door | 2,565 | 582 | 17 | 2.2 | T8 |
| person_sits_down / stands_up | 2,430 / 2,376 | ~250 | 16-17 | 1.0 | T2 (stays) |
| hand_interacts_with_person | 1,902 | 257 | 22 | 2.7 | T9 |
| person_transfers_object | 1,069 | 235 | 18 | 2.5 | T5, T9 |
| person_embraces_person | 345 | 135 | 16 | 3.8 | T9 |
| **person_abandons_package** | **1** | 1 | 1 | 3.7 | – |
| person_steals_object | 5 | 4 | 2 | 4.4 | – |
| vehicle and other person activities | ~17k | | | | not used in Stage C v1 |

What this changes (2026-12-01, after reading the annotation files):
- **Abandonment is not labelled in MEVA** (1 instance), and **boxes exist only during each
  annotated activity** (a put-down person: ~16 frames). So "puts it down and walks away" cannot
  come from labels: walking away is PIPE geometry, and the VLM templates were cut to what the
  labels support (above). The end-to-end staged cases (§5.6) will need PIPE tracks.
- **No annotations on the IR cameras** (G474, G475, G476, G479; 0 activities). IR is a
  robustness gap: no labelled night / IR data.
- **Naming:** `person_enters_scene_through_structure` = coming *out* of a door into view (T8
  "comes out through"), `..._exits_scene_...` = going in.
- Object actors are typed `bag` or `other` (T1 truth); persons `person`.
- The `contrib` folder (9,885 files, other annotators) is not used in v1.

### Stage C pipeline (built 2026-12-01)

`video_train/cctv_data.py` (commands in its docstring), `video_train/box_render.py` (the one
renderer for training and `watch`), `video_train/attr_sets.py` (PA-100K / PETA),
`video_train/mevid_crops.py` (MEVID crops and labelling sheets).

- **Sample** = one target (a person track, an object track or a static bag spot) over one
  window of one clip, with every template question the labels answer about it, rendered once
  with the box and packed as turns (Stage A/B format). Windows: activity span ±1 s (persons),
  object span (T1), ~1 s before / after the event (T3), 3-4 s around it (T4); outside the
  annotated span the box is held at its nearest known position.
- **Rules** (`meva_samples`): put down → T5 "puts it down", the bag's T1, T4 "a person puts it
  down", T3 before = no bag / after = bag; pick up → T5 "picks it up", T4 "already there" (before
  it), T3 reversed; transfer with 2 persons and an object → giver / receiver by which person is
  nearest the object at its first / last frame (T5 "hands it to another person", T9 hands over /
  receives); carry (person in no put-down / pick-up / transfer) → T5 "keeps carrying it"; talks to
  person (no overlapping exchange) → T9 talks; texting / phone / reading / sitting down with no
  overlapping person-person activity → T9 "no interaction"; enters / exits through structure → T8.
  Median target box under 16 px → every answer `unclear`.
- **Selection:** ≤ 500 samples per (template, answer) for train, ≤ 100 per split for dev and test.
- **Box test pairs:** same clip and template (T1/T5/T8/T9), different answers, window IoU ≥ 0.8
  (e.g. giver / receiver); both get the union window. T3/T4 are not paired (a wider window
  can change their answer).
- **Checked on one real clip** (G341, 12 samples): rendered boxes land within 3 px of the
  annotation; 0.2-1 s per sample; snippets 65-270 KB (6k samples ≈ 1 GB, far below the 16 GB
  estimated earlier).
- **Known weak spots:** `n_persons` (crowd slice) counts only persons with an annotated activity
  in the window; T4's last two options and T8's "passes by" have no training data; VIRAT is not
  in v1.

### Storage

- Drive free on 2026-12-01: **79 GB** (Mac 143 GB). All annotated MEVA (~184 h) is ~200+ GB:
  does not fit.
- MEVA videos go through the Mac in batches of 100 clips (~12 GB) into
  `~/.cache/openjev-video/meva/`; `cctv_data cut` renders that batch's samples to
  `<DATA_ROOT>/vdm/cctv/snippets/` and deletes each video once all its samples are rendered.
  Dev / test clips come first (batches 00, 01, ...), so the eval sets can be fixed before the
  train batches finish. Download size: printed by `cctv_data split` (`download_gb`).
- Download commands are given to you to run.

---

## 5. Evaluation (fixed before training)

All on `stageB_ep1` first (the starting point), then on the Stage C adapter. Never the base model.

1. **Held-out cameras per template.** MEVA cameras split once (seed 0): ~5 of the 28 annotated
   cameras held out entirely for test (≥ 1 indoor), 3 more for dev (date split dropped: whole
   cameras held out is stricter). MEVID test identities split into dev / test. Per template:
   accuracy, ECE (10 bins), Brier, and selective accuracy / coverage at τ = 0.80
   (`cctv_data report`). Fewer than 200 questions: reported with the CI, not used for decisions.
2. **Box test.** All pairs `split` finds in dev / test (same clip and question, two targets
   with different answers). Metrics: both right; same answer for both boxes (should be low).
3. **Robustness slices.** IR vs EO (only if labelled IR data is found; none in MEVA); target box height < 40 / 40-80 / > 80 px; crowd (person tracks
   in window ≤ 2 / 3-6 / > 6, annotated persons only); indoor / outdoor (per camera and day);
   MEVA vs MEVID. Reported per slice with CIs.
4. **Stage A / B hold.** Stage A dev sets, benchmarks and `trafficqa_dev`, paired sign test vs
   `stageB_ep1` (same as the Stage B check).
5. **Calibration.** Temperature per template fitted on CCTV dev (held-out-camera dev split,
   separate from the test cameras); τ chosen there.
6. **End-to-end staged cases (later).** MEVA put-down-and-leave events (rule above; only 1
   labelled abandonment exists) on held-out cameras, where the actor's later sightings on
   neighbouring cameras are known (MEVID identities or the time table), turned into cases with
   ground truth (owner track, where the owner went, right final
   status). Scored on final status, risk, time to decision, `watch` calls, human taps. The case
   list is frozen before the first run.

Latency for all of it: model compute only; decode, crop and render reported apart.

---

## 6. Kaggle feasibility test

Question: can Kaggle (T4 ×2 or P100, 16 GB each, no bf16, ~30 h / week, 12 h sessions) run
Stage C, and is it faster than the Mac (Stage B: ~16 s / video, ~128 s per 8-video step)?

Build first (minimal):
1. `video_train/torch_qwen3vl.py`: transformers `Qwen3VLForConditionalGeneration` + PEFT LoRA
   (r 8, alpha 16, same 7 projections, language model only), same `Inputs.encode` (official
   processor, identical ids and pixels), same per-turn loss, gradient checkpointing.
2. `video_train/convert_adapter.py`: MLX `openjev-lora-v1` → PEFT. `lora_a` (in, r) →
   `lora_A.weight` (r, in), `lora_b` (r, out) → `lora_B.weight` (out, r), scale alpha / r = 2;
   key map `language_model.model.layers.N...` → PEFT names; assert every tensor maps (36 layers
   × 7 = 252 pairs).

Then one session on Kaggle, with 8 pre-decoded Perception Test videos (frames as JPG in a private
Kaggle dataset; check Perception Test's licence before upload; no VIRAT / PETA / research-only
data ever goes to Kaggle):

| check | pass |
|---|---|
| precision path | fp16 weights + fp32 LoRA on one T4; any inf / NaN in the forward → fp32 base split over 2 × T4 (reported as the fallback) |
| forward agreement with MLX `stageB_ep1` | on 100 dev questions: ≥ 98% same answer where MLX decides by ≥ 0.1, mean \|ΔP(correct)\| ≤ 0.01 (the Stage 0 gate) |
| loss agreement | per-video loss on the 8 videos within 2% of MLX |
| gradient agreement | one step from `stageB_ep1` on the same batch: median cosine of LoRA gradients per layer vs MLX ≥ 0.95 |
| speed | s / step (8 videos, 16 frames), peak memory; model load and data read reported apart |

Report: s / step and agreement numbers; then you decide. Back-of-envelope: Stage C at 625 steps
needs s / step ≤ ~170 to fit in two 12 h sessions.

---

## Decisions log

- **2026-12-01 (Stage C pipeline)**
  - Playbook v1: T2 and T10 retired; T5 options are actions only; T8 is in / out; colour
    vocabulary gains "pink or purple". Why: MEVA boxes exist only during annotated activities,
    so leaving / staying / returning are PIPE geometry, not VLM labels.
  - Camera-only split (5 test, 3 dev cameras, seed 0, ≥ 1 indoor test camera); no date split.
  - MEVID outfits labelled by Claude (your request), recorded as model labels.
  - VIRAT left out of v1 (not in the download list; agreement needed).
  - Stage C v1 trains all templates at 16 frames.
- **2026-12-01 (review)**
  - Detector: **RT-DETRv2** (Apache-2.0, via `transformers`). Why: no AGPL obligations on the
    served harness or the HF release, runs on MPS through a library we already use, COCO has
    person / backpack / handbag / suitcase. YOLOX stays the fallback if speed on the Mac is short.
  - Media-read deny rules applied in `.claude/settings.json` (video and image extensions, and
    `<DATA_ROOT>/harness/`). `.claude/` is git-ignored, so the rules are local to this checkout.
  - MEVA batch download through the Mac: approved.
  - Abandonment truth derived from put-down + leaves (§4): approved.
  - Demo maps MEVA's buildings to airport zones in the camera map: approved.
- **2026-12-01** Plan written. Architecture fixed (above). VIRAT and PETA: training only, never
  in demos, never uploaded. MEVA is the demo footage (CC BY 4.0, attribution shown).

## Open questions for review

1. None open. Next: labels (Claude), then the commands in the Stage C pipeline section.
