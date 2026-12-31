---
id: MIN-05
kind: numeric
title: Limiting early raids buys time on open islands
status: draft
summary: More people remained while raids could only reach next door. Most of that
  lead disappeared once distant raids resumed.
regime:
  preset: minimal
  sizes:
  - 16
  - 20
  restricted_rounds: 10
  endpoint: 20
  simulation_run: run-14b2fbe3
  data: runs/minimal/early_control.h5
artifacts:
- file: evolutionary/island.py
  role: script
  label: Attack choices among reachable residents
  anchor: fight
- file: scripts/explore/early_raid_control.py
  role: script
  label: Temporary restriction, baseline replay and paired population comparison
- file: runs/minimal/early_control.png
  role: figure
  label: Each line shows the mean difference in residents across 32 paired starts
    on one map size. Both islands allow free travel. The shaded rounds limit raids
    on one island to immediate neighbors. The other island allows distant raids throughout.
    Positive values favor the temporary limit.
- run_id: run-2b47207f
- file: lemmata/receipts/rcpt-8d0ed699e49c.json
  run_id: run-2b47207f
  role: verification_receipt
conventions_sha256: 9c0af196262da2391f68428c693110aa1ebcff28982f84774204b691f27ce3ba
curated_by: agent
cluster: Current World Rules
created_at: '2026-12-31T21:52:55+00:00'
updated_at: '2026-12-31T21:57:03+00:00'
edges:
- target: A-03
  kind: assumes
  note: Keeps local mating enabled
- target: MIN-04
  kind: cites
  note: Tests the early increase in raids
---

Both islands let everyone travel. On one island, residents could only raid their immediate neighbors for ten rounds. Once they could raid farther afield, attacks surged and the population gap shrank. By round twenty there was no clear winner across starting islands.

### Technical details

The endpoint chosen before running this comparison was population at round 20. We paired the same 32 starting seeds per map size as MIN-04. Only the attack candidates changed in rounds 1–10, requiring a shared tile edge at the start of the round. Ordinary attack rules resumed in round 11. The unmodified runs reproduced the baseline through round 20. With travel closed, adding the limit left every recorded count unchanged. No distant raid occurred during the restricted window.

With travel open, the temporary limit raised mean round-10 population from 7.38 to 15.03 on 16 × 16 islands and from 12.31 to 23.28 on 20 × 20 islands. By round 20 those means were 4.31 versus 4.66 and 7.41 versus 10.59. The restricted islands finished ahead, tied or behind in 10/11/11 and 18/2/12 pairs. Median paired differences were 0 and +1 residents. Two-sided exact sign tests dropping ties give p = 1.000 and 0.362.

Mean raids per founder on 16 × 16 maps changed from 6.39 to 5.00 with the limit in rounds 1–10 and from 3.38 to 6.06 in rounds 11–20. On 20 × 20 maps the corresponding changes were 6.61 to 5.35 and 3.98 to 5.86. The later burst could partly reflect the greater number of residents still able to raid. These comparisons leave long-term survival and the effect of permanent limits open.
