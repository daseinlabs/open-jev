# CCTV investigation harness plan

Running record for the `harness` branch. Same rules as `docs/video-decision-model-plan.md`:
design fixed before results, decisions dated, newest decision wins. The video model is the
fine-tuned Qwen3-VL-4B with the `stageC_ep1` LoRA adapter (Stage C, §4; it continues from `stageB_ep1`).

## Goal

A harness that investigates CCTV incidents with our video model as a tool, and a Stage C
fine-tune that makes the model good at the harness's questions.

- Playbook 1: unattended / abandoned bag at an airport. Playbook 2 (later): missing child in a park.
- Release: demos and a non-commercial Hugging Face release only (never sold). **Public demos
  never show clips from research-only datasets.**
- Footage never leaves the machine.

## Architecture (decided 2026-12-01, not reopened here)

| layer | what | decides |
|---|---|---|
| PIPE | open-source detection, tracking, re-ID, static-object trigger, index (always on) | who and where |
| CODE (harness) | camera map, clock sync, case file, time search, walking-time and same-moment rules, candidates, playbook rules | what is possible |
| VLM (our model) | `watch()`: calibrated probabilities over a template's options, about the boxed target only | what happened |
| INVESTIGATOR | code since 2026-12-11 (`harness/investigate.py`): the playbook stages and rules run in a fixed order per still object; the Claude Code session is retired for this playbook | what to ask next, resolve / escalate |
| HUMAN | reads `report.html` (static, alerts first) and acts on alerts | final authority |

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
| S0 trigger | a bag object still ≥ 90 s (every one becomes a case) | – | PIPE `candidates` |
| S1 confirm | is it a bag | T1 | window where the object is most in view (pixels) |
| S2 appearance | when did it arrive, when was it taken | – | pixels at the spot vs its still look (correlation ≥ 0.6, ignoring times a person box covers it): `scene.presence` |
| S3 owner | who brought it | T4, T5 | SAM 2 follows the object back from just after it arrives; the person whose box moves the way it moves is the owner; else the person covering it as it appears; there from the start: every still person with it ≥ 3 s in its first 10 s, and it counts as left only when all of them have left (`scene.carrier`, `scene.keepers`) |
| S4 describe | owner's description, fixed vocabulary | T6 | 4 attributes on SAM 2 owner boxes |
| S5 follow | did the owner leave it, where did they go | – | SAM 2 follows the owner (1 s steps, 4 s once still); a box counts at score ≥ 2.2; "with it" = their box covers ≥ 20% of the object, or its bottom edge is within 0.2 of their height of the object's base (`scene.near`); back = with it ≥ 3 s; then SAM 2 at 4/s to the frame edge (`scene.follow_owner`, `scene.exit_route`). Other cameras: not yet |
| S6 taken | who took it | T5, T6 | SAM 2 follows the object forward from its last still moment; description compared with the owner's |
| S7 decide | resolve or escalate | – | rules below, `report.html` |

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

An answer counts only if its top option is not `unclear` and its calibrated probability is ≥
**τ = 0.80**. The rules decide from code facts (S2-S6); model answers confirm the object (R1),
describe people (R5, R6) and are shown as evidence. Applied in this order by `harness/investigate.py`.

| rule | when | action |
|---|---|---|
| R1 not a bag | T1 = another object (confident) | `FALSE_ALARM` |
| R2 no owner | nobody brings it and nobody stays with it at the start | `ESCALATE` low ("owner not on this camera") |
| R3 attended | the owner is never away from it for 60 s | `ATTENDED` |
| R4 left | the owner is away 60 s and it is still there | `ESCALATE` medium, with where the owner went |
| R5 owner took it | taken by someone whose T6 answers match the owner's | `RESOLVED_OWNER_RETURNED` |
| R6 someone else took it | taken by someone who does not match | `ESCALATE` high |

Every clip of a person uses that person's SAM 2 boxes, so all questions in a case are about the
same person. Output: `<DATA_ROOT>/harness/report.html` (static, no server), alerts first.

---

## 2. Code, CLI and case file (since 2026-12-11)

The 2026-12-01 design here (an LLM investigator claiming cases from a queue and calling tools
such as `track_show`, `subject_set`, `human_ask`, and a local operator server) is retired. The
playbook now runs as code, one case per still object.

| file | what |
|---|---|
| `harness/pipe.py` | RT-DETRv2 + ByteTrack index per clip; `candidates`: bag objects still ≥ `static_s` |
| `harness/scene.py` | pixels and SAM 2: `presence` (arrived / taken), `carrier`, `keepers`, `follow_owner`, `exit_route` |
| `harness/sam.py` | SAM 2.1 tiny streaming tracker (`track`, `follow`) |
| `harness/tools.py` | case store, `watch` (our model on the boxed subject), `show` (clip only), `decide` |
| `harness/investigate.py` | stages S1–S6 and rules R1–R6 per still object |
| `harness/__main__.py` | CLI; `report.html` is the template for the static report |

```
python -m harness run [--clip <MEVA clip> ...]   # index if needed, investigate, write report.html
python -m harness report                          # rebuild report.html from the case files
python -m harness.pipe index --clip <MEVA clip>   # detector index only
```

Case file `<DATA_ROOT>/harness/cases/<clip>_<object>.json`: `object` (the still box and times),
`subjects` (`bag`, `owner`, `owner_route`, `taker`, each with its own boxes `[[t, x1, y1, x2,
y2]]`), `facts` (arrived, taken, owner, owner_left_at, owner_away_s, owner_description,
owner_exit, taker), `timeline` (every model answer with probabilities), `clips`
(`clips/<case>/<n>.mp4`) and `decision` (status, risk, summary). Statuses: `FALSE_ALARM`,
`ATTENDED`, `RESOLVED_OWNER_RETURNED`, `ESCALATE` (risk low / medium / high).

Model clips are rendered from the subject's boxes, so a question is only ever about that subject.
`model_s` is compute only; `decode_s` is reported apart.

### Camera map (not built yet)

Following an owner to other cameras needs a site file (`harness/sites/<site>.yaml`: zones,
neighbouring cameras, walking times, clock offsets; for MEVA from its clip time table and KRTD
files). Until then "where did they go" ends at the frame edge.

---

## 3. PIPE components

We integrate, we don't train. Licence checked 2026-12-01 (repo pages / GitHub API).

| role | choice | licence | why / note |
|---|---|---|---|
| person + bag detection | **RT-DETRv2** (COCO weights; classes person, backpack, handbag, suitcase), via `transformers` — decided 2026-12-01 | Apache-2.0 | runs on MPS through a library we already use; Ultralytics YOLO is AGPL-3.0 (fine for a non-commercial open release, but it binds the whole served harness). YOLOX (Apache-2.0) is the YOLO-family fallback. D-FINE (Apache-2.0) only with COCO-only checkpoints: its Objects365 checkpoints carry Objects365 terms. |
| open-vocabulary check (optional) | OWLv2 base | Apache-2.0 (model card says research output) | only if COCO's bag classes miss airport luggage types in testing |
| tracking (in camera) | **ByteTrack** (reference code or `supervision`'s implementation) | MIT | BoT-SORT (MIT) if camera motion / ID switches need it. BoxMOT is AGPL-3.0: not used. |
| re-ID embeddings | **OSNet-AIN x1.0** from torchreid, MSMT17 weights | code MIT; MSMT17 is research-only | not Duke weights (DukeMTMC withdrawn). Re-ID accuracy measured on MEVID test (CC BY) before use. |
| still objects | code: bag object (tracks at one spot, plus same-time duplicate boxes) whose centre stays within 25% of its size for ≥ 90 s; one case per spot per clip; not a case when it sits inside a person box above their feet ≥ 90% of its still time (`pipe.on_person`); there from the start at the spot of a case in the camera's previous clip → noted on that case (`continues_in`), no new case | ours | see decisions log 2026-12-08, 2026-12-11 run 5 |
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

- **2026-12-16 (run 6: operator review of run 5, 20 cases)** Findings: 11 cases boxed part of a
  seated person (hooded man on G331 in three clips, the man in the beanie in three, torsos, legs) and
  the model called most of them a bag (T1 0.84-0.99), so T1 cannot reject them; the same object got a
  case in each clip it sits in (15-10 `b1073` = 15-15 `b1`); bags on the floor with nobody at them were
  ATTENDED because "with it" was within half a person's height (a seated person a step away counted);
  school G330 `b2` (03-12) escalated low although a person sits with it, because with an arrival time only
  a carrier was looked for. Changes: (1) objects inside a person box above their feet ≥ 90% of their
  still time are not cases (`pipe.on_person`, logged); (2) one case per spot per clip; an object there
  from the start at the spot of a not-taken case in the previous clip of the camera is noted on that
  case; (3) "with it" = box covers ≥ 20% of the object or bottom edge within 0.2 of their height of its
  base; (4) nobody seen bringing it → the people sitting with it then are the owners (`keepers`).
  Not fixed: a bag worn by a man the detector never boxes (15-15 `b5`) is still a case.

- **2026-12-11 (run 5, redesign: owner-centred, SAM 2, automated)** Review of run 4: questions in one case
  were about different things (the bag, a passer-by, another passer-by; in `b1225` a woman walking
  behind the desk). Root causes, all general: (1) identities came from ByteTrack at 10 fps, which
  splits bags into dozens of tracks and swaps people; (2) "with the bag" was 2D box geometry, so
  strangers in front, behind or beside it counted and the owner did not; (3) the LLM investigator
  chose whom to ask about; (4) per-video patches on top (held share, weak person boxes, ±1 s,
  covers_bag, T1/repeat guards, R1b/R1c, the run-3 R3). All removed. New design: every still object
  is a case; arrival and removal from the spot's pixels; owner = the person SAM 2 sees carrying it
  there (or holding it at the start); abandoned = that owner away 60 s; strangers never count; the
  stages run as code; static report instead of the local server. SAM 2.1 tiny via `transformers`
  (~0.7 s/frame on MPS), used only on short windows and to follow one owner. Objects there from the
  start: anyone sitting with it in its first 10 s may own it, so it counts as left only when all of
  them have left. MLX and MPS caches are cleared after each call (the process otherwise grew to 17 GB).
  Result on 15 clips (70 min): 53 still objects → 10 FALSE_ALARM, 34 ATTENDED, 9 ESCALATE (4 medium,
  5 low). `b1225` (the labelled abandonment): owner = the woman SAM 2 follows carrying it in, leaves at
  the right edge at 192 s, ESCALATE medium. `b697` (hood) and `b85`: ATTENDED. Known wrong:
  15-15 `b5` (a backpack worn by a man the detector never boxes; the people boxed beside him all leave)
  ESCALATE medium. T6 is rarely confident on these owners. Not yet: other cameras.

- **2026-12-11 (run 4: fixed bag box, weak person boxes, watch guards)** Review of run 3.
  `b85`: T1 at 15-19 s fell in a 15 s detection gap, so the clip showed a box carried over from a
  wide 10.4 s detection (suitcase plus what a passer-by held); the man standing in front of it (p36)
  was missed by the feet distance. `b1225`: the T5 re-ask moved the window by 0.4 s (same clip twice).
  `b697`: the hooded seated man is a person box ≥ 0.5 in only 15% of the frames where his hood is a
  "backpack"; on the same 230-234 s, T1 says bag 0.53 on the hood box and another object 0.83 on his
  person box, so the box, not the model, is wrong. Changes: the bag uses one fixed (median) box at
  every detection time; `watch` refuses T1 on a bag window detected < 50% and a repeat of the same
  question/target on a window overlapping ≥ 80%; `near_bag` also lists people whose box covers the
  bag; the index keeps untracked person boxes at 0.3-0.5 (`weak_persons`, detector re-run on all 15
  clips); the held check counts them within ±1 s and needs ≥ 60% (b697 74%, b85 50%, b1225 9%;
  thin margin, tuned on these cases); R1c. Result: 2 cases. `b1225` ESCALATE medium (owner p307,
  T5 0.59 not confident; repeat re-asks refused). `b85` ESCALATE low (T1 0.98 at 172-176 s, p36
  leans "puts it down" 0.60 on one window, p32 unclear). Run-3 cases archived to `cases_run3/`.
- **2026-12-10 (run 3: T5 windows, owner search at footage start)** Review of run 2. `b1225`:
  T5 on the owner over 186-192 s said "keeps carrying it" 0.98, but p307's track is only
  187.8-191.1 s, so half the clip was a box with nobody in it. `watch` now cuts a person window
  to the track's own time; INVESTIGATOR.md says to centre T5 on the closest approach (about 3 s, as
  in training). Result: "puts it down" 0.59 / 0.57 (not confident, "picks it up" second), no longer
  wrong. A tight 3 s T5 on passer-by p341 said "puts it down" 0.74 although nothing new appears
  (the 8 s window said "keeps carrying" 0.998): short windows next to a bag on the floor lean to
  "puts it down", so geometry (bag there before the person) overrides. `b85`: R3 skipped all owner
  steps for a bag there at the start; now it still T5s the people near it at `first_seen`: p36
  walks off with their own things (0.98), p32 is unclear (0.41) and stays a possible owner.
  Run-2 cases archived to `cases_run2/`, `clips_run2/`.
- **2026-12-10 (run 2: trigger fixes)** After the operator review of run 1. Trigger: (1) skip bag
  objects whose box is ≥ 50% inside a person box in ≥ 50% of their boxes (`HELD_IN`,
  `HELD_SHARE`): run 1's `b1124`, `b1073`, `b1100`, `b55` were 100% inside, `b1135` 79%,
  `b1225` 1%; 40 objects skipped across the 15 clips. (3) Two bag tracks that exist at the same
  time and share ≥ 50% of the smaller box are one object (`SAME_OBJ`), and tools draw one box per
  moment (highest score). (4) `first_seen` and `present_at_start` (first 15 s) go in the case;
  `timesearch` removed. (5) R1b. Result: 9 cases → 3. `b1225` ESCALATE medium (same owner,
  `p307`); `b85` (suitcase there before the footage) ESCALATE low under the new R3; `b697` (a
  man's chest boxed as a backpack; the person detector mostly misses him, so (1) can't catch it)
  closed FALSE_ALARM by R1b (T1 0.65, 0.53).
  Tried and reverted: (2) "attended" by gap between the bag box and person boxes (in person
  heights) instead of feet-to-bag-centre in bag widths. It made `b1225` never fire: a stranger
  (`p172`) sits on the bench beside the bag the whole time. "Owner sitting next to their bag" and
  "stranger sitting next to a left bag" look the same by distance; (1) already covers the owner
  case (her box contains her bag). A same-spot merge by box containment without the same-time
  condition was also reverted: it chained `b1225` onto 138 tracks back to 0 s.
  Still open: the jacket-type box (detector boxes part of an object COCO has no class for):
  SAM 2 box refinement if it matters again; T5 still unreliable; tuned on one positive.
- **2026-12-10 (first end-to-end run, 9 MEVA cases, `stageC_ep1`)** Investigator (Claude Code,
  text only) ran all 9 cases through the CLI with `python -m harness serve` holding the model; an
  operator page (`harness/operator.html`, served by `serve` at `/`) shows the cases live.
  Results: `b1225` (MEVA's only `person_abandons_package`) → ESCALATE medium, owner `p307` who
  leaves the frame right at 191 s (matches the label). Other 8: 2 ATTENDED, 2 ESCALATE low
  (person stood ~2 widths away for ~60 s then left), 1 ESCALATE low with a human tap (object kind
  unclear), 3 ESCALATE medium (owner unknown, R3). Model ~8-40 s per `watch` call.
  Problems found, not yet fixed:
  - `timesearch` is unusable: T3 says "a bag is there" (p 0.81-0.87) on the empty spot before the
    put-down, so the search ran to t_lo (121 s vs the true 188 s). T4 ("a person puts it down",
    0.995) and the tracker (bag first at 188.7 s) were right. T3 needs negatives (empty spot,
    bag not yet there) in Stage C, or S2 should use the bag track's first time from code.
  - T5 is rarely confident (6 of 8 asks < 0.80) and once confidently wrong (`p307` "keeps
    carrying it", 0.98, while putting the bag down). Owners were picked by geometry.
  - Attended radius 2.0 is too tight at a bus stop: people waiting with their bag stand at
    2.0-2.8 widths (`b1100`, `b55`, `b1135`), which fires the trigger and defeats R2.
  - R3 escalates every case whose owner the tracker never saw near the bag (3 of 9), and MEVA
    labels none of them: likely false alarms. Needs a lower risk or an operator tap instead.
  - Owners split into many short person tracks (`b697`: `p307`, `p322`, `p351`-`p370`); no tool
    links them yet.
  - `near_bag` / `track_show` write no timeline entry, so geometry-based decisions cite a
    `subject_set` entry instead.
  - Fixed: `case_list` crashed on macOS `._*.json` sidecar files on the external drive.
- **2026-12-08 (S0 trigger)** Still tolerance 0.1 → 0.25 of the bag's box size (`STILL_FRAC`
  0.125); a person counts as attending only after ≥ 3 s inside the attended radius
  (`ATTEND_MIN_S`). Why: 15 MEVA clips gave 0 cases; MEVA's only `person_abandons_package`
  (`2018-03-15.15-15-00.15-20-00.bus.G331`, bag left at 188 s) was tracked (`b1225`) but was still
  only 53 s at 0.1 (overlapping duplicate bag tracks jitter > 8 px) and alone only 28 s (five
  passers-by inside the radius for 0.4-1.9 s each). Then still = ≥ 95 % of boxes within the
  tolerance (`STILL_IN`), not all: a few stray duplicate boxes 24-26 px off still failed it.
  Tuned on that single positive. Result on 15 clips: 9 cases; `b1225` fires at 297 s; none of
  the other 8 lies near a MEVA object label (unverified, not proven false).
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
