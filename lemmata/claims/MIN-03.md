---
id: MIN-03
kind: numeric
title: Fully open islands survived less often on larger maps too
status: draft
summary: On both larger maps, more islands survived with closed borders than with
  free passage. Choosing who could cross looked promising on the largest map, but
  only six pairs there disagreed on survival.
regime:
  preset: minimal
  sides:
  - 24
  - 28
  rounds: 300
  first_seed: 72000
  seeds: 16
  simulation_runs:
  - run-bed05a3b
  - run-cb0c1d0c
  data:
  - runs/minimal/replication_mononoke.h5
  - runs/minimal/replication_haku.h5
artifacts:
- file: scripts/explore/run_minimal.py
  role: script
  label: Same island construction and event counts
  anchor: trial
- file: scripts/explore/replicate_minimal.py
  role: script
  label: Two disjoint blocks of paired starting islands
- file: scripts/explore/plot_minimal.py
  role: script
  label: Combine both blocks and compare survival
  anchor: replication
- file: runs/minimal/large_islands.png
  role: figure
  label: Share of 16 paired islands per size retaining at least three residents at
    round 300. Points compare five passage rules with local mating available in every
    case. Counts label each point and bars give 95% Wilson intervals.
- run_id: run-a4615c74
- file: lemmata/receipts/rcpt-8451a9d92897.json
  run_id: run-a4615c74
  role: verification_receipt
conventions_sha256: 9c0af196262da2391f68428c693110aa1ebcff28982f84774204b691f27ce3ba
curated_by: agent
cluster: Current World Rules
created_at: '2026-12-31T21:40:33+00:00'
updated_at: '2026-12-31T21:52:20+00:00'
edges:
- target: A-03
  kind: assumes
  note: Keeps local mating enabled
- target: MIN-02
  kind: cites
  note: Checks the same local permit shuffle
---

The largest island gives a reason to keep studying selective passage. When owners chose whom to admit, 14 of 16 islands survived. With their local passes shuffled among immediate neighbors, 10 survived. The advantage was absent on the other new map size.

### Technical details

Each seed from 72000 to 72015 supplied matched starting conditions for all five rules at each size. The 24 × 24 and 28 × 28 maps started with 36 and 49 residents. All settings allowed willing, eligible neighbors to mate. Survival required at least three residents at round 300. Closed, 25% random and fully open counts were 13, 9 and 6 on 24 × 24, and 12, 11 and 6 on 28 × 28. Size and founding population vary together.

At 24 × 24, selective and shuffled admission both yielded 10 survivors among 16 islands, with two pairs favoring each rule. At 28 × 28, five pairs favored selection and one favored shuffling. The exact two-sided paired sign tests give p = 1.0 and 0.219. This is insufficient to infer a size effect.

Haku completed both blocks. Two interrupted attempts on Mononoke contributed no observations. The first block retains its original assignment name in the file. Its host attribute records where it ran. The combined analysis checked seed axes, rule order and population balance for every round.
