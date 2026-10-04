---
type: Reference
title: Coverage-controlled DaLA v2
description: Shared composition, preservation, audit and release machinery; implementation evidence and remaining work.
status: draft
generated: {by: codex/gpt-6, at: '2026-10-02T14:00:00+00:00'}
---
# Agreed release contract

This supersedes the initial mixture suggestions in the
[coverage assessment](language-coverage-assessment.md). Keep **50% clean
controls** as the preferred ratio for both tasks. The additional-only decision
below permits a lower ratio when unused clean controls are exhausted; controls
must never be duplicated to reach 50%. For erroneous rows
in every language and split/view, cap each linguistic family or spelling
mechanism at 20%, spelling-containing rows at two thirds and grammar-containing
rows at two thirds. Mixed rows count toward both. Repeated edits in a family
count once toward its row prevalence.

Error counts 1–6 follow 50%, 25%, 12.5%, 6.25%, 3.125%, 3.125%.
The current exact selector uses multiples of 32, so it may leave up to 31 rows
below a requested target even with ample candidates. Maximize compliant volume;
do not pad with duplicated sentences or relax linguistic validity. These are
coverage goals, not estimates of natural error frequencies.

# Additional-only release decision (2026-10-03)

V2 is an addition to published v1, not a replacement. Its pair targets count
new accepted correct–incorrect pairs only. First exhaust suitable previously
unused originals in the available source pool; then generate new corruptions
of historical originals where needed. Never re-export a published v1 pair.
“Exhaust” means eligible material within the documented available sources and
quality/coverage constraints, not all possible sentences on the internet.

Clean controls must be unique within each task across v1 and v2 and across
splits. The same sentence can serve both tasks; a correct sentence appearing as
a correction target is not itself another clean-control row. Reusing an original
must not automatically emit its clean control again. Aim for 50% clean controls:
decouple clean-control selection from corruption-pair selection and supply
independently screened, unused correct sentences up to the number of new
erroneous rows. If unused clean sentences run out, continue producing qualifying
new pairs toward the pair target. A lower clean fraction is explicitly allowed;
never duplicate controls or cap pair production solely to reach 50%. Report
actual clean and erroneous row counts and their ratio per language, task and
split. Do not assume historical v1 exports have an exact 50% ratio; measure them
separately from the v2 ratio. The earlier strict-ratio capacity limit is superseded
by this user clarification.

The additional-only implementation and CPU campaign are now documented in
[additional v2 production](additional-v2-production.md). Published-v1 indexes,
fresh-first generation, independent controls, repeated-original selection and
independent export validation are implemented. The older diagnostic exporter
still supports its original paired-row format for inventories without the
additional-only marker; production uses the new path. Existing pilot artifacts
are not automatically promoted. Original v1 files remain untouched.

# Preservation and provenance

Existing releases and original correct–incorrect files remain intact. The v2
generator additionally stores each processed canonical parent record unchanged in
`retained_parent_pairs` in its candidate SQLite database. This includes records
that cannot meet v2 requirements. `retention_status` distinguishes retained-only
records (with a reason) from imported candidates requiring new audit. A pilot
limit restricts which parents are processed; it does not archive the entire
source dataset. Full original source files remain checksum-pinned in inventory.

In the pre-additional-only diagnostic implementation, where exact licensed edits
are available, the existing incorrect sentence is imported unchanged as a
candidate alongside new alternatives. Such published v1 pairs must be excluded
from the additional-only release. Old admission and
audit metadata remain provenance, not v2 approval. Resume deduplicates the same
pair and rejects conflicting records sharing an ID. Selection can omit surplus
or noncompliant pairs without deleting the retained originals.

The earlier eight non-Danish exports admitted task rows; the newer twelve
admitted complete pairs. Some candidate-parent inventories include old rejected
pairs, so retained does not mean previously accepted. Danish inherited records
lack exact document lineage and need recovery before a compliant v2 release;
the raw old files remain preserved. Danish diagnostic parents are adapted,
deduplicated sentence records, not a lossless archive of the legacy task rows;
the pinned raw files remain their authoritative archive.

# Shared implementation

`config/coverage_v2.json` defines the versioned contract. Language resources
remain separate. `dala/coverage_v2.py` supplies explicit grammar taxonomy and
spelling mechanisms. `dala/composition_v2.py` generates independent edits,
preserves an applicable singleton per family, and explores grammar-only,
spelling-only and mixed alternatives. It prefers distinct families within a
composition. Training-only counts of supporting documents can prioritize
low-yield families; held-out observations are not used to tune generation.
[Training-only support counts](../artifacts/language-coverage-20261002/v2/train-family-support.json)
are available for all 21 language pilots. These counts use completed local
screens and must be reassessed after model audit.

`scripts/dala_v2.py` provides inventory, baseline, accepted_baseline, generate,
screen, priorities, audit, select, export and validate commands. Input/resource,
code and policy fingerprints prevent accidental mixed-version resumption.
Generation currently reuses old canonical originals; it does not yet expand
into all available raw source documents.

Screening uses existing language-specific checkers, separately on each edit
and the complete composition. `dala/audit_v2.py` requires model judgments on
original correctness, introduced error, meaning preservation and plausibility,
for each isolated edit and the complete result. Invalid responses and outages
remain pending; cached negatives remain negatives. An old audit is insufficient.

`dala/selection_v2.py` applies joint hard caps, exact error-count geometry and
text uniqueness using integer optimization. Training is selected first;
representative held-out partitions track its family proportions, while challenge
partitions favor broad family coverage. Both must obey the contract. Documents
cannot cross these partitions. A solver timeout is unresolved, not an approved
release. Production-size optimization remains to be evaluated: current variables
are individual candidates rather than grouped capacities.

`dala/release_v2.py` independently validates the on-disk package, hashes, edits,
audits, distribution and paired clean/corrupted task rows. Export requires all
five partitions. Upload and live DFM replacement have not been performed for v2.

# Evidence and limits

The initial 21-language CPU pilots produced **43,112 candidates**, of which
**41,883 passed local screening**. These are alternatives, not distinct selected
pairs. None has a v2 model audit yet. Dictionary-based screens and grammar
checkers have different coverage; their pass rates are not comparable estimates
of precision. See the [pilot receipt](../artifacts/language-coverage-20261002/v2/pilot-summary.json)
and [structural checks](../artifacts/language-coverage-20261002/v2-pilot-structural-validation.json).

The Danish legacy path remains separate and unchanged: **77,014 rule
comparisons and four end-to-end runs** reproduced rows, CSV output and RNG state
in the [equivalence receipt](../artifacts/language-coverage-20261002/danish-v2-equivalence.json).
Tests cover caps, composition, strict audit admission, optimization, exported
controls and independent package validation. Fixture audits are synthetic test
inputs, not linguistic evidence. Pair-preservation tests cover exact retention,
resume, unsupported edits and absence of inherited approval. The focused suite
passed 23 tests including optimization; the parser-environment full suite passed
228 tests with six SciPy-dependent skips covered by that focused run. A real
[English preservation pilot](../artifacts/language-coverage-20261002/v2/preservation-pilot.json)
retained all 30 processed old pairs unchanged in a pool of 328 alternatives;
resuming generated no new work. The subsequent
[21-language preservation pilot](../artifacts/language-coverage-20261002/v2/preservation-all.json)
retained 630 parent records and imported all 600 non-Danish pairs with exact
text equality and no inherited v2 approval. The 30 Danish diagnostic parents
remain retained-only because exact edit annotations are unavailable.

An agent inspection identified one clearly incorrect English original and
recorded a v2 source exclusion in `config/v2-source-review/en.json`. This is not
native human review. No new native linguistic validation has been performed.

# Remaining work

* Expand language-specific attested spelling and grammar evidence, especially
  deficient families identified in the assessment; shared generation alone
  does not create linguistic breadth.
* Add document-backed source expansion and recover Danish lineage.
* Restore an available model audit endpoint and pin its model/revision; the
  previous localhost:8600–8607 pool was unavailable when checked.
* Audit candidates, measure accepted coverage and per-family losses, then
  generate additional opportunities from training-only diagnostics.
* Evaluate production-scale selection, independently validate releases and
  conduct native review before treating automated acceptance as precision.

Useful local commands (from the repository root):

```sh
python -m scripts.dala_v2 --help
python -m unittest discover -s tests -p test_coverage_v2.py
python scripts/validate_wiki.py
```

The DaLA environment has parser dependencies; the HRM Python environment has
SciPy for optimization. Run solver tests in the latter if SciPy is unavailable
in the parser environment. All current generated v2 artifacts are local under
`la_output/v2/`, separate from published releases.
