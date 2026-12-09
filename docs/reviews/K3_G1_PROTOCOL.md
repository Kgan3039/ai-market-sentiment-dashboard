# K3 G1 theme-assignment review protocol

Proposed protocol ID: `k3-g1-v1`. Draft for Kartik's approval under #60.
Record approval against the exact document revision before registering the
protocol in #74 or drawing a release sample. Changes that can alter a verdict
after ratification require a new protocol ID.

## Review one placement

Judge one canonical story's persisted placement in one ticker-day theme set.
Use the sheet's story title and description, theme label, sibling story titles,
ticker and trading day. For Other coverage or exclusions, use the placement
reason and any theme context captured in the review packet. Use only frozen
evidence supplied identically to both reviewers. Keep live publisher pages and
outside knowledge out of the review.

- For a named theme, mark `correct` when a substantive part of the story fits
  the theme as shown by its label and examples. A shared ticker, keyword, or
  passing reference alone is insufficient. Several themes can be defensible
  for a multi-topic story. Judge the actual placement on its own merits.
- For Other coverage, mark `correct` when the story is relevant and the
  available evidence supports leaving it outside the named themes. If the
  standard sheet lacks the context needed to judge this, capture the named
  themes and representative sibling titles in the frozen review packet before
  sampling.
- For an excluded story, mark `correct` only when the supplied evidence
  supports exclusion under the documented placement policy. A relevant
  canonical story dropped from display is `incorrect` under AC-4.
- Mark `incorrect` when the placement is contradicted or the supplied evidence
  cannot establish that it fits. Explain insufficient evidence in the notes
  so it can be distinguished from a clear mismatch. A blank verdict is
  unfinished review. Keep ambiguous rows in the sample.

## Practice examples

| Story and placement | Verdict | Reason |
|---|---|---|
| Acme raises its full-year revenue forecast, in “Acme earnings and guidance” | `correct` | The forecast is directly covered. |
| Acme recalls a product, in “Acme earnings and guidance” | `incorrect` | The shared company does not establish a guidance link. |
| Acme announces layoffs alongside a forecast cut, in “Acme earnings and guidance” | `correct` | The forecast cut supports the placement even if a restructuring theme could also fit. |
| “Acme shares move after update,” with no description, in “Acme earnings and guidance” | `incorrect` | The supplied text does not identify the update as earnings or guidance. |
| Acme appoints a director, in Other coverage when the named themes concern earnings and a product recall | `correct` | The appointment is relevant to the ticker and outside both themes. |

## Run the round

Before sampling, record the eligible soak window, tickers, population and
exclusion rules, seed, tooling revision, protocol revision, two reviewers,
and a distinct adjudicator. Use the existing G1 sheet columns and manifests
described in [the review tooling guide](README.md). Give reviewers separate
copies of the same frozen packet and have them record verdicts independently
before sharing either sheet. Avoid having reviewers judge their own stage's
output where possible.

For each disagreement, the adjudicator applies the same rules and records the
final verdict, identity, timestamp, and rationale against the original row ID.
Preserve both original sheets. Resolve every sampled row before reporting a
complete round. Report initial reviewer agreement and the adjudicated fraction
of correct placements. G1 requires at least 75% correct across at least 80
unique sampled assignments, subject to the existing eligibility checks.
