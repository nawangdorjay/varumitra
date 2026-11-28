# VaruMitra — Evaluation methodology

Every number quoted in README/ARCHITECTURE is printed by
`scripts/run_eval.py` on demand. No hand-claimed metrics.

## 1. Segmentation

* **Sets:** 24 tiles at levels spanning 0.18–0.85, seeds never used in
  training (training seeds 1000+, eval seeds 5,000,000+).
* **Metrics:** IoU on the water class, precision, recall at threshold 0.5.
* **TTA:** horizontal-flip averaging, same as production inference.
* **Current:** IoU 0.9998 (synthetic basin). **Real-data goal:** ≥ 0.75 on
  held-out Indian WorldFloods events; protocol: train on non-Indian
  events, hold out Indian events, per-tile IoU then event-mean.

## 2. Forecast

* **Sets:** fresh-seed synthetic series (`seed=999`), 8,400 windows.
* **Event definition:** a window is *truth-high* if the realised gauge
  path crosses the block danger level within 72 h; *pred-high* if the P90
  path crosses it.
* **Metrics:** CSI = H/(H+M+FA), POD = H/(H+M), FAR = FA/(H+FA).
* **Current:** CSI 0.90 / POD 1.00 / FAR 0.10. **Real-data goal:** CSI ≥
  0.60, FAR < 0.25 on IMD/CWC series for the chosen district.

## 3. Voice agent

* **Text intent gold set:** 6 utterances (Hindi/Assamese/Bhojpuri code
  phrases) → water/injury/cattle flags; keyword parser accuracy.
* **Intake machine:** deterministic DTMF path verified against expected
  answers.
* **Alert scripts:** non-empty composition check for all three languages.
* **Current:** 0.83 text accuracy (2 misses on negation phrasing — known
  limitation, DTMF channel is the reliable path). **Deployment gate:** WER
  ≤ 15% with the production ASR + ≥ 70% task success on a 300-clip gold
  set, after community review of the Assamese/Bhojpuri packs.

## 4. Routing

* **Feasibility:** zero capacity violations, all assigned via open routes.
* **Runtime:** wall-clock of the assignment call (target < 5 s).
* **Current:** 0 violations, 0.04 s for 59 needing villages / 20 shelters.
  Unassigned villages are honestly reported (capacity-bound in the demo
  scenario) — the dashboard shows them, no silent drops.

## 5. Known limitations (kept visible, per the capstone discipline)

1. Demo district is synthetic; metrics prove pipeline, not real-world skill.
2. Exposure is village-centroid coarse (5×5 neighbourhood), not building-level.
3. Voice text parsing is keyword-based; negation edge cases remain.
4. One archived event replayed; live mode needs the real-data swap (§7 of
   ARCHITECTURE).
5. Assamese/Bhojpuri strings require community review before deployment.
