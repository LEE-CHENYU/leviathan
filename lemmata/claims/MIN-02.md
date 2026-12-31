---
id: MIN-02
kind: numeric
title: Choosing who crosses has no clear survival advantage yet
status: draft
summary: Choosing which neighbors get a pass helped some islands and hurt others.
  The difference in the share of islands with at least three residents changed direction
  with map size.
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
- file: runs/minimal/baseline_selection.png
  role: figure
  label: Each point is the round-300 population with selective admission minus the
    population with shuffled local permits, sorted within map size. Counts below each
    size show pairs where only one island retained at least three residents out of
    32 paired seeds.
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
  note: Keep direct mating and inherited rules fixed
---

A landowner can change who meets whom even while issuing exactly one pass. In a three-household test, switching that pass prevented a birth between the two outer households. Across whole islands, neither admission rule consistently kept more populations alive.

### Technical details

For each owner and round the control shuffled permissions among distinct immediate neighbors, preserving that owner’s number of local grants in its current situation. Distant decisions stayed intact at that instant. Later paths and permit counts can diverge. The intervention changed at least one decision in the first 50 rounds of all 64 shuffled runs. Parental transfers were excluded from voluntary gifts.

The same 32 seeds were paired within each map size. At round 300, selective and shuffled survival counts were 6 and 8 on 16 × 16 maps and 14 and 11 on 20 × 20 maps. The pairs in which only one treatment survived split 2 versus 4 and 7 versus 4. Exact two-sided paired sign tests give p = 0.688 and 0.549. Mean final population under selective admission was slightly lower at both sizes, by 2.59 and 1.09 residents. One selective island recovered from fewer than three residents at round 250, so a small group is not an absorbing state. The present comparison has few discordant pairs and cannot establish equivalence or an effect of scale.
