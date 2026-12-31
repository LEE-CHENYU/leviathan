---
id: MIN-04
kind: numeric
title: Open borders bring an early burst of raids
status: draft
summary: During the first ten rounds, fully open islands saw more raids in 61 of 64
  comparisons. The gap narrowed in the next ten rounds.
regime:
  preset: minimal
  sizes:
  - 16
  - 20
  primary_window: 10
  simulation_run: run-0f3b2590
  data: runs/minimal/baseline.h5
  analysis_run: run-51ceffda
artifacts:
- file: scripts/explore/run_minimal.py
  role: script
  label: Round by round events on paired islands
  anchor: trial
- file: scripts/explore/early_minimal.py
  role: script
  label: Matched early event counts and time windows
- file: runs/minimal/early_raids.png
  role: figure
  label: Each dot is one matched starting island, comparing all-open with all-closed
    borders while direct neighbors can mate in both cases. The vertical axis shows
    the difference in cumulative raid events per founder. Horizontal bars mark the
    median for 32 pairs per size, and shading marks the first ten rounds.
- run_id: run-2f4bb8cd
- file: lemmata/receipts/rcpt-dda76cc58b16.json
  run_id: run-2f4bb8cd
  role: verification_receipt
conventions_sha256: 9c0af196262da2391f68428c693110aa1ebcff28982f84774204b691f27ce3ba
curated_by: agent
cluster: Current World Rules
created_at: '2026-12-31T21:48:31+00:00'
updated_at: '2026-12-31T21:51:42+00:00'
edges:
- target: A-03
  kind: assumes
  note: Neighbors may mate with closed borders
- target: MIN-01
  kind: cites
  note: Follows up on the survival gap
---

On both map sizes, the surge in raids came before any island fell below three residents. Fully open islands also had slightly more births on average in the first ten rounds. A rush of contacts can bring both opportunities and danger.

### Technical details

This exploratory comparison followed MIN-01. It reuses 32 paired starting islands at each size. Immediate neighbors could always mate. We divided cumulative raid events by the number of founders, keeping the denominator fixed as populations changed. Over rounds 1–10 the means for closed and open islands were 3.35 and 6.39 on 16 × 16 maps and 3.89 and 6.61 on 20 × 20 maps. The open member of each pair had more raids in 30/32 and 31/32 cases. Two-sided exact sign tests within each size give p = 2.46 × 10⁻⁷ and 1.54 × 10⁻⁸. These are exploratory tests. Both sizes use the same seed numbers.

The difference was visible by round 5. In rounds 11–20 the open islands had fewer new raids on average in both sizes. Some had already lost much of their population by then. Counts per founder need not reflect a change in individual aggression. Voluntary food gifts, excluding endowments, were less frequent on average during rounds 1–10 at both sizes. Testing whether the early attacks cause later losses requires a separate intervention on raids.
