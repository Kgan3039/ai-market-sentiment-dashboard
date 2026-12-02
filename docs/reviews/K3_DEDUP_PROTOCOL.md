# K3 G4 dedup pair review protocol

Proposed protocol ID: `k3-dedup-v1`. Draft for Kartik's approval under #60.
Record approval against the exact document revision before drawing the #119
sample. Changes that can alter a verdict after ratification require a new ID.

## Review one pair

Decide whether merging two ingested items into one canonical story would
preserve their substantive reporting, with both source links retained. Give
both reviewers the same frozen title, description, outlet, publication time
and canonical URL for each item, as available. If additional persisted article
text is used, declare it in advance and supply it to both reviewers. Use only
the frozen packet. Hide similarity scores and predicted labels.

- Mark `duplicate` for a copy or syndicated republication of the same
  underlying report. Headline edits, attribution differences and copy edits
  can preserve the underlying report.
- Mark `distinct` for independent reporting, a separate event or a follow-up
  with material new information, such as a changed outcome, new figures or
  substantive additional reporting. A common company or event is insufficient
  on its own.
- When the supplied evidence cannot establish a shared underlying report,
  mark `distinct` and record insufficient evidence in the notes. Preserve
  those pairs and report how many final decisions used this rule. A blank
  verdict is unfinished review.

## Practice examples

| Pair | Verdict | Reason |
|---|---|---|
| Two outlets carry the same attributed wire copy with different headlines | `duplicate` | Same underlying report. |
| Two newsrooms separately cover the same earnings release, with different reporting | `distinct` | The shared event does not establish a shared report. |
| One article says regulators may approve a deal, and the other reports that approval has been granted | `distinct` | The second report changes the outcome. |
| Two generic headlines say “Acme shares rise,” with no descriptions or other evidence of a common report | `distinct` | The available evidence is insufficient to establish duplication. |

## Run the round

Preregister the eligible ingestion window and source population, pair selection
rules and similarity bands, target of about 150 pairs, seed, and reviewer and
adjudicator identities. Record the dedup configuration and version under test.
Freeze a manifest with stable pair IDs, both persisted source IDs per pair,
and the evidence shown. Use real ingested items for the official round and
keep practice material separate.

Give two reviewers separate copies of the same packet. Each records pair ID,
verdict, identity, timestamp and notes independently. A third person adjudicates
every disagreement with a final verdict, timestamp, identity and rationale.
Preserve both original sheets, the adjudication sheet and the final labels.
Record how the verdicts map to the evaluator's input format.

Reproduce the score from the frozen manifest, final labels and dedup
configuration. Report pair counts, true positives, false positives, false
negatives, precision and recall. Apply the existing G4 thresholds of 85%
precision and 75% recall. Record a miss and open a focused follow-up. Preserve
the original draw and labels and use separate development data for tuning.
