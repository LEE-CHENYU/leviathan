---
id: MIN-01
kind: numeric
title: Families can persist when every border closes
status: draft
summary: When neighbors could have children across closed borders, every closed island
  we tested saw births. Almost a third of the smaller islands and over half of the
  larger ones still have families after 300 rounds.
regime:
  preset: minimal
  rounds: 300
  simulation_run: run-0f3b2590
  data: runs/minimal/baseline.h5
  sides:
  - 16
  - 20
  seeds: 71000–71031
  survival: at least three residents at round 300
artifacts:
- file: scripts/explore/run_minimal.py
  role: script
  label: Paired islands across local mating and permission controls
  anchor: trial
- file: runs/minimal/baseline_families.png
  role: figure
  label: At least three residents remain at round 300. Each point shows the fraction
    of 32 matched starting islands per map size. Labels give survivor counts and bars
    show 95% Wilson intervals. Compare mating rules at passage probabilities 0, 0.25
    and 1.
- file: scripts/explore/plot_minimal.py
  role: script
  label: Paired comparisons and uncertainty intervals
- file: tests/test_minimal.py
  role: script
  label: Border and mating controls
- run_id: run-99d816cc
- file: lemmata/receipts/rcpt-1965fd286a6c.json
  run_id: run-99d816cc
  role: verification_receipt
conventions_sha256: 9c0af196262da2391f68428c693110aa1ebcff28982f84774204b691f27ce3ba
curated_by: agent
cluster: Current World Rules
created_at: '2026-12-31T21:33:13+00:00'
updated_at: '2026-12-31T21:47:42+00:00'
edges:
- target: A-03
  kind: assumes
  note: Vary only local mating access and passage
- target: PERC-01
  kind: cites
  note: Revisits an earlier explanation for closed island losses
---

Closing every border once guaranteed that everyone would eventually die without children. Letting immediate neighbors have children removes that guarantee. Some families keep going even when nobody can travel through anyone else’s land.

### Technical details

The minimal preset starts with 16 or 25 founders on 16 × 16 or 20 × 20 oasis maps. We replayed 32 seeds per size across both mating rules and three fixed passage probabilities. We continued with two residents and only stopped at extinction or round 300. With zero passage the permit rule produced no births. Direct mating produced births in all 64 closed worlds and at least three residents at round 300 in 10/32 and 20/32. These two counts were unchanged between rounds 200 and 300.

At a 25% chance of granting passage, survival went from 5 to 7 and from 6 to 10 worlds. Fully open runs matched round by round for all recorded fields under both mating rules. Holding local mating fixed, survival was highest under closure among the three probabilities tested at both sizes. The grid is too coarse to locate an optimum. This intervention isolates the mating rule within the simplified island. It cannot assign causes to the earlier modern-preset results in PERC-01.
