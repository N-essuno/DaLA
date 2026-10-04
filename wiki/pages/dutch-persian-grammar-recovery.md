---
type: Experiment
title: Dutch and Persian grammar recovery
description: Additive repair of checker-limited Dutch and sparse Persian grammar production, with same-source measurements and explicit GPU-audit requirements.
status: draft
generated: {by: codex/gpt-6, at: "2026-10-03T21:25:19.077844+00:00"}
sources:
  - id: nl_probe
    resource: /work/mimir/DaLA/la_output/v2/grammar-recovery-v4/nl/probe/report.json
    title: Dutch paired-source grammar probe
  - id: fa_probe
    resource: /work/mimir/DaLA/la_output/v2/grammar-recovery-v5/fa/probe-10000/report.json
    title: Persian paired-source 10000-sentence grammar probe
  - id: perfect
    resource: https://sites.la.utexas.edu/persian_online_resources/verbs/past-perfect/
    title: University of Texas Persian past perfect
  - id: modal
    resource: https://sites.la.utexas.edu/persian_online_resources/prepositions/prepositional-phrases/
    title: University of Texas Persian subjunctive under bayad
  - id: object
    resource: https://sites.la.utexas.edu/persian_online_resources/language-specific-grammar/direct-object-marker-2/
    title: University of Texas Persian definite object marking
---
# Recovery after CPU volume completion

The [original CPU completion report](v2-cpu-completion.md) remains a historical
snapshot, not certification of sufficient realized coverage. Dutch and Persian
are reopened for additive, grammar-targeted CPU generation. Existing candidate
pools and controls remain preserved. No GPU audit or upload is performed.

## Dutch diagnosis and changes

The prior stalled-tail diagnostic showed checker misses for 3,329/3,345 proposed
verb-dt candidates and 3,961/4,050 subject–verb candidates. LanguageTool's failure
to detect an edit is not evidence that the edit is grammatical. The recovery
profile explicitly lists reviewed rule IDs eligible for the existing
SelectedGrammarCheck path: unchanged source checks and spelling requirements,
but a missed licensed grammatical edit is retained as requiring GPU audit.
Evidence does not claim independent confirmation of that grammatical error.

A shared explicit-subject context now also uses the pinned Dutch singular/plural
verb inventory for simple preceding singular common-noun subjects. Native input
excludes quantity/collective heads; coordinated, postverbal and complex noun
phrases remain blocked. Rules and inflections are not imported from another
language. Article-gender production is not a recovery target.

Agent inspection caught a reporting complement misparsed as a relative clause
(`Ook vermeldt het rapport dat ...`). Recovery therefore restricts relative edits
to a unique subject relative, while allowing native passive-subject labels and
one intervening comma. Human antecedents and factual/complement-clause heads
remain excluded. One fragmentary Dutch source is quarantined by exact hash.

The paired-source 2,000-control diagnostic measures distinct originals, not
multiplied compositions. Subject–verb support rises from 2 to 220 originals,
demonstrative agreement from 8 to 406, adjective inflection from 13 to 20,
verb-dt from 0 to 12, possessives from 0 to 3, and subject relatives from 0 to 1.
Pronoun case remains 39 and preposition case 3. These smaller families still
need targeted production; the profile change alone does not meet their targets.
Source failures stay rejected.[^nl_probe]

## Persian amendment

The native profile now recognizes explicitly person/number-marked present
subjunctives with a missing VerbForm tag as finite. It does not infer subjunctive
mood from an unmarked form. An explicit `باید` auxiliary licenses present
subjunctive-to-present-indicative proposals; past indicative is never included.
Existing mood mappings are additionally filtered by native stem/prefix identity
to prevent Seraji's collapsed active/passive lemma from licensing
`بشود` → `می‌کند`.[^modal]

New perfect-participle corruption uses 29 explicit, native-attested pairs under
one adjacent past copula. Both endpoints must share an attested verb lemma.
This is a sixth grammar family, not spelling relabelled as grammar.[^perfect]

Object-marker deletion extends to simple demonstrative-specific noun objects,
with an overt subject and finite predicate; indefinite, coordinated and complex
objects remain excluded. Number rules gain more native cardinals and allow a
possessor on a closed-list nonhuman singular subject; inanimate plural/honorific
exceptions are unchanged.[^object]

In a paired 10,000-control sample, distinct source support changed as follows:

| Family | Before | After | After original forms |
|---|---:|---:|---:|
| Verb person | 1,124 | 1,124 | 72 |
| Verb number | 86 | 114 | 29 |
| Noun number | 145 | 159 | 40 |
| Object marking | 91 | 124 | 35 |
| Subordinate/modal mood | 11 | 42 | 13 |
| Perfect participle | 0 | 116 | 19 |

These are automatic candidate yields from existing control sources, not an
independent precision estimate or a random sample of the entire corpus.
Subsequent agent inspection quarantined two malformed Persian originals by hash;
the final v6 profile includes those exclusions. The table precedes these
exclusions and must not be described as accepted output.[^fa_probe]

## Production contract and checks

Shared runner support for explicit per-family/per-split recovery targets disables
volume chasing and attempts only requested underfilled families. It does not
relax final family/category caps. Every run uses an immutable exclusion index
combining v1 (where applicable) with the existing exported v2 pairs and controls.
Fresh originals are still tried before old-original fallback. Therefore early
fresh-stage pair throughput can be low while already-used sources are deferred.

Inputs: `la_output/v2/grammar-recovery-v6/{nl,fa}`. Frozen runtime:
`la_output/v2/grammar-recovery-runtime-v1`. Additive outputs:
`la_output/v2/grammar-recovery-production-v3/{nl,fa}/output`.
Initial allocation: 128 clients per language, 256 total, inside the existing
320-logical-CPU affinity, leaving 64 logical CPUs reserved.

38 focused tests passed. Seven Dutch and nine Persian real-parser probes passed,
including quantity/coordination, relative/complement distinctions, inanimate
plural, honorific, licensed past-indicative and lexical-voice exclusions. Some
negative examples are also source-filtered; candidate guards were tested even
when source filters reject them. These tests are automatic. Recorded example
inspection is by the agent. No native human linguistic validation is claimed.

[^nl_probe]: Dutch paired-source report, linked in sources.
[^fa_probe]: Persian paired-source report, linked in sources.
[^perfect]: University of Texas Persian Online, Past Perfect.
[^modal]: University of Texas Persian Online, Prepositional Phrases, subjunctive example.
[^object]: University of Texas Persian Online, Direct Object Marker 2.

## Present-perfect/future extension and stronger capacity check

A subsequent 10,000-source probe in `grammar-recovery-v7/fa/probe-10000/report.json`
measured 168 perfect-participle originals across 22 forms (including explicit
present `است`) and 32 formal-future-complement originals across seven forms.
All seven Persian grammar families now have corpus support in that diagnostic.
The future rule preserves the future auxiliary and changes only its required
attested past-stem complement to the same verb's participle. Twelve Persian
real-parser regression probes passed. These remain CPU candidates requiring audit.

Native evidence also includes
[UT present perfect](https://sites.la.utexas.edu/persian_online_resources/verbs/present-perfect/)
and [UT formal-future examples](https://sites.la.utexas.edu/persian_online_resources/phonology/stress/).
The shared exact-phrase retriever scanned all 651,054 source chunks and prepared
258,779 original paragraphs for replay, preserving IDs, offsets and splits.
This catches opportunities in chunks processed before the new auxiliary rules.
Retrieval is not acceptance; receipt: `la_output/v2/grammar-recovery-fa-auxiliary-replay/retrieval.json`.

A full category traversal of the preserved original pools found:

| Language | Grammar only | Mixed | Spelling only |
|---|---:|---:|---:|
| Dutch | 45,310 | 43,448 | 776,238 |
| Persian | 14,687 | 37,705 | 907,293 |

Under the spelling membership cap, at least one third of selected erroneous pairs
must be grammar-only. Therefore Persian's original pool has a **stronger necessary
ceiling of 44,032 pairs**, before audit, family/split constraints or geometry.
The previous 96,416 figure was explicitly a loose upper bound using grammar-bearing
pairs; it was not an attainable-size claim. Dutch's existing family-based ceiling
of 81,824 is still tighter than its pure-category bound. Recovery targets were
increased to account for pure-category supply, rather than relying on mixed rows.
Evidence: `wiki/artifacts/dutch-persian-base-categories-20261003.json`.

Current recovery inventories are `grammar-recovery-production-v5/{nl,fa}`;
outputs remain `grammar-recovery-production-v3/{nl,fa}/output` so all retained
recovery pairs survive reviewed exact-identity migrations. Dutch uses the v6
linguistic inputs; Persian the v7 inputs. Allocation is 128 Dutch + 190 Persian
clients, with two CPU preparation workers reserved for an all-language category
capacity scan: 320 total. No GPU is used.

The read-only minute watcher and `scripts.supervise_grammar_recovery` record
progress. The supervisor flags families projecting beyond six hours over a
15-minute window, without automatically waiving them. On source/target completion
it traverses the supplemental export and transfers released workers to the other
language. Unexpected process exit is recorded as needing attention. It never
claims that unmet coverage targets were satisfied, never audits and never uploads.

[Audit readiness manifest](../artifacts/v2-audit-readiness-20261003.json): the other
32 languages have completed CPU exports without pending checker rows; their
candidate readiness does not certify target-sized balanced releases.

## CPU recovery completion (2026-10-04)

Both recovery runs finished and released all generation workers. Export traversal
counts 137,888 additional Dutch grammar pairs and 114,360 controls; Persian adds
58,971 grammar pairs and 48,258 controls. Each supplemental export has zero
duplicate clean controls and zero pending checker rows. These are automatic
structural checks, not human linguistic validation or GPU acceptance.

Recovery targets remain unmet: Dutch relative-pronoun supply remains short, and
Persian falls short across several requested families. Completion does not waive
these gaps. Original pools are preserved separately. All 34 languages now have
CPU exports available for audit; no GPU audit has started.

The [current pool manifest](../artifacts/v2-auditable-pools-20261004.json) records
30,021,970 candidate pairs and 5,548,818 controls including the supplements.
[Full category accounting](../artifacts/v2-pure-category-capacity-20261003.json)
also shows pure-grammar shortages outside Dutch/Persian; audit readiness does not
certify nominal balanced release size. Completion receipts preserve the actual
family counts and unmet targets:
[Dutch](../artifacts/nl-grammar-recovery-completion-20261004.json),
[Persian](../artifacts/fa-grammar-recovery-completion-20261004.json).
