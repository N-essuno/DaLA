---
type: Reference
title: Language-specific linguistic expansion for DaLA v2
description: Separate evidence-backed language inputs, compiled additions, real-parser checks and unresolved coverage gaps across 21 languages.
status: draft
generated: {by: codex/gpt-6, at: '2026-10-02T09:22:50.921502+00:00'}
sources:
  - id: recipes
    resource: ../../config/linguistic-expansion/
    title: Language-owned grammar constraints, spelling source lock and parser probes
  - id: compilation
    resource: ../artifacts/linguistic-expansion-20261002/compilation.json
    title: Compilation receipts for all 21 languages
  - id: libreoffice
    resource: https://github.com/LibreOffice/core/tree/4f3909125e153f15585f50c854adac68fd6b3cce/extras/source/autocorr/lang
    title: Pinned LibreOffice authored autocorrection lists
  - id: nynorsk
    resource: https://nynorsksenteret.no/blogg/nynorskkompetane-pa-veg
    title: Nynorsk-specific educational error examples
  - id: iceec
    resource: https://github.com/antonkarl/iceErrorCorpus/tree/85279da197ede40ab3d49e44b37d159964d30bad
    title: Icelandic Error Corpus, pinned source
  - id: uagec
    resource: https://github.com/grammarly/ua-gec/tree/4757f72f192c4a41e4c8fb1d9690a948f87cf6d6
    title: Ukrainian GEC corpus, official training annotations only
  - id: finnish-quantity
    resource: https://link.springer.com/article/10.1007/s11145-021-10217-7
    title: Spelling in Finnish — the case of the double consonant
---
Latest all-language implementation and measured follow-up: [all-language gap report](all-language-gap-closure.md). The earlier queue below is historical.

# Scope and interpretation

**Later update:** [Priority-gap implementation](priority-language-gaps.md) expands
Nynorsk to 21 screened lexical mappings and adds Romanian object relatives plus
Ukrainian/German/Polish verb-governed case. The table below is the earlier v4/v5
snapshot; see the linked page for v8 source support and remaining limitations.

The user explicitly prioritized linguistic breadth over further scaling or
balancing infrastructure. Model audits are deferred. Existing releases and
correct–incorrect pairs remain intact; new books and profiles are separate.
The 50% clean-control requirement remains unchanged.

The counts below distinguish the **observed old grammar families** from
**new compiled inputs**. A mapping is not a linguistic family, an accepted
sentence, or evidence of representative split coverage. No language is certified
fully covered. The observed baseline comes from the
[21-language assessment](language-coverage-assessment.md).

C3 denotes three existing character operators: for English/Dutch, consonant
insertion/de-doubling and transposition; for the other C3 languages, internal
letter deletion, transposition and language-owned character substitutions
(often diacritics). C5 adds both consonant-doubling directions to the latter
set. These are synthetic mechanisms, not observed learner-error categories.
Lexical additions are independently dictionary-screened; the table does not
claim every mapping occurs in our clean sources.

| Language | Spelling coverage and new lexical mappings | Observed grammar families → additions | Remaining priority |
|---|---|---|---|
| Danish | Existing dictionary +246; real-word confusion separate | 12 → finite-verb/negation order | Legacy fallback/source quality; actual spelling yield |
| English | Attested lexical inventory + C3 | 6 → subject/object pronouns, prepositional case, a/an onset | Broader contextual grammar and lower spelling concentration |
| Dutch | Attested lexical inventory + C3 | 8 → subject/object pronouns, prepositional case | Article dominance; d/dt and verbs need source opportunities |
| Bokmål | C5 +328 authored spellings | 8 → prepositional pronouns, finite-verb order | Demonstrate syntax yield across splits |
| Nynorsk | C5 +2 documented spellings | 8 → prepositional pronouns, finite-verb order | Much broader Nynorsk-specific spelling evidence |
| Swedish | C5 +75 authored spellings | 8 → prepositional pronouns, finite-verb order | Compound boundaries and contextual breadth |
| Icelandic | C5 +57 repeated corpus spellings | 12, including case/agreement/person | Finite-person contexts remain thin |
| Faroese | C5 +299 curated spellings | 12, including case/agreement/person | Sparse source contexts and adjective families |
| Polish | C5 +238 authored spellings | 11, including case/agreement/verbs | Pronoun-case and verb contexts |
| German | Existing lexical + C3 +88 spellings | 11 → finite-verb order | Determiner-gender dominance; case/adjective depth |
| French | C3 +198 authored spellings | 8 → explicitly required subjunctive | Homophones/elision; parser mood accuracy |
| Czech | Existing lexical + C3 +304 spellings | 10, including case/agreement/verbs | Finite-person depth |
| Spanish | C3 +320 authored spellings | 8 → explicitly required subjunctive | Reduce nominal-agreement dominance |
| Italian | C3 +62 authored spellings | 8 → explicitly required subjunctive | More verbal contexts; contracted-token abstention |
| Portuguese pt-PT | C3 +1,471 authored spellings | 8 → explicitly required subjunctive | Verbal/context breadth; keep pt-BR separate |
| Catalan | C3 +107 authored spellings | 8 → explicitly required subjunctive | Verbs and clitic constructions |
| Greek | C3 +language-specific vowel/digraph confusions | 8 → governed accusative | Few verbs; no imported lexical-error inventory |
| Romanian | C3 +3,409 spellings, heavily diacritic-related | 8 → subjunctive, with explicit third-person agreement guard | Actual grammar yield; spelling-mechanism concentration |
| Finnish | C3 +quantity/gemination generator +11 Voikko spellings | 6 → pre/postposition-governed partitive/genitive | Additional spelling evidence and verb contexts |
| Estonian | C3 +language-specific quantity confusions | 6 → postposition-governed genitive | No imported lexical-error inventory; more grammar |
| Ukrainian | Existing 2 lexical + C3 +1,112 training-corpus spellings | 9, including case/agreement/verbs | Grammar opportunities; avoid remaining spelling dominance |

Compiled total: **8,327 new lexical mappings** across 18 languages. English and
Dutch received contextual grammar additions; Greek and Estonian received
language-specific generators rather than imported lexical spelling mappings.
Detailed rule/form counts and screening reasons are in the receipts.[^compilation]

# Evidence isolation and exclusions

All linguistic strings, forms, marker phrases, phonographic groups and sources
are language-owned inputs. Shared code handles syntactic licensing, feature
matching, protected spans, compilation and lexical rejection.[^recipes]

LibreOffice entries are **authored autocorrection evidence**, not estimates of
learner-error frequency. Entries are limited to single lowercase words,
nonidentity and local spelling changes, with an accepted source and independently
rejected target. Ambiguous corrections, accepted variants, abbreviations,
multiword edits and most long transformations are excluded.[^libreoffice]

Additional sources are pinned per language: Voikko for Finnish, GiellaLT typo
resources for Faroese/Bokmål, IceEC for Icelandic, and official UA-GEC training
annotations for Ukrainian. Curated software typo resources must not later count
as independent held-out checker evaluations. Exact upstream licenses and hashes
are recorded in the source lock and book receipts.

IceEC has no upstream train/test split in the imported raw file. A stable writer
group hash reserves 20% before extracting errors; only typo/nonword corrections
supported by at least two training documents enter this expansion. The upstream
path component `testCorpus` is the corpus's name, not an official held-out split.
No benchmark-independence claim is made for the resulting partition.[^iceec]

Ukrainian uses only `gec-only/train` spelling annotations, excluding fluency and
test data. One-support exact lexical pairs are allowed after lexical screening;
support counts are retained. These are not generalized grammatical patterns or
claims that every error is common.[^uagec]

The supposed GiellaLT Nynorsk typo resource contains a Sámi template example;
it was rejected rather than imported. The two new Nynorsk mappings are explicit
educational examples (`kven → kvem`, `korleis → kvissleis`). Bokmål-to-Nynorsk
conversion and pre-2012 norm lists are not spelling-error inventories.[^nynorsk]

# Grammar licensing and implementation evidence

Case government requires an explicitly listed language-specific adposition,
direction and parsed nominal dependency. Mood changes require a listed,
contiguous clause marker, finite present form, matching lexical features, and
an indicative alternative not valid in the licensed context. Bare `que` and
ambiguous Catalan `perquè` are not general licenses. Copular/auxiliary mood uses
the associated clause's marker and protects its dependencies. Romanian's
number-underspecified subjunctives additionally require an explicit pronoun
whose number/person independently agrees with the replacement.

Pronoun case changes exclude coordination, ellipsis and unlicensed prepositions.
English a/an changes use a closed pronunciation-aware onset list. Word-order
edits are restricted to pronoun-initial independent declaratives with adjacent
finite verb and negation, excluding questions, quotation and subordinate clauses.

Live parser probes exposed explicit whitespace tokens in Stanza output that
initially suppressed contextual rules. The new operators now ignore whitespace
for syntactic adjacency while preserving exact character offsets. Real parser
mistags, missing dictionary forms and syncretism still cause abstention. No
blanket relaxation was introduced to force higher yield.

Agent-authored examples exercise new grammar through actual parsers for Danish,
English, Dutch, Bokmål, Nynorsk, Swedish, German, Finnish, Estonian, Greek,
French, Spanish, Italian, pt-PT, Catalan and Romanian. These are **automatic integration
checks plus agent inspection**, not corpus representativeness or native-speaker
validation. Negative/abstaining examples remain in the probe output.

# Reproduction and continuation

Inputs: `config/linguistic-expansion/`. Compiler:
`scripts/expand_linguistic_inputs.py`. Corpus evidence normalizer:
`scripts/prepare_spelling_evidence_v2.py`. Parser probes:
`scripts/probe_linguistic_expansion.py`. Shared licensing:
`dala/contextual_mappings.py` and opt-in morphology contexts. Old rulebooks
remain unchanged. The coverage taxonomy version is `dala-coverage-v2.2`;
composition ratios did not change.

Compiled books/profiles/receipts:
`la_output/v2/linguistic-expansion-v4/{language}/`.
Final pinned inventory: `la_output/v2/linguistic-expansion-v4/inventory-final.json`.
Bounded source-sentence generation uses `scripts/run_dala_v2_pilots.py`, 100
parents per inherited split, eight language subprocesses, at
`la_output/v2/linguistic-expansion-v4/yield-final/`.
Earlier exploratory `yield-pilot/` outputs include a fixed integration failure
and must not be reported as the final validation run.

Next acceptance criterion is realized breadth **within each split**: family and
spelling-mechanism shares, distinct lemmas and exact edits, document diversity,
and meaningful support for rare grammar. Zero or tiny yields trigger targeted
source-opportunity discovery or additional language-specific rules. Compiled
mapping counts alone cannot close a language's coverage gap. Auditing remains
deferred by user instruction; it is not a blocker to this linguistic work.

[^recipes]: Each recipe's source entries carry its language and exact scope.
[^compilation]: Generated receipts preserve parent/new rulebook hashes, mappings and rejection counts.
[^libreoffice]: Pinned authored lists, independently screened; no learner-frequency interpretation.
[^nynorsk]: Nynorsksenteret examples, not a broad error corpus.
[^iceec]: Pinned Icelandic raw annotations with a locally defined writer-disjoint evidence partition.
[^uagec]: Pinned official training annotations only; error type restricted to spelling.

Automatic regression result after operator integration: **235 tests passed,
6 skipped** in the parser environment (SciPy-dependent tests are unavailable
there). These checks do not establish linguistic precision.

`scripts/find_linguistic_opportunities.py` retrieves source parents for the
new guarded constructions and existing thin verb/pronoun families. It scans at
most 50,000 parents per inherited split and retains at most 40 textual matches
per rule. Textual matches must still pass the normal parser and rule guards.
Held-out retrieval is restricted to the already assigned **challenge** documents;
it does not replace or tune representative evaluation samples. The actual
parent records are copied unchanged with source hashes and split assignments.
The current retrieval is `linguistic-expansion-v4/opportunities-v3/`; earlier
partial retrieval directories are exploratory and preserved. Generation uses
the same `scripts.run_dala_v2_pilots.py` entry point and shared pipeline.

`scripts/report_linguistic_expansion.py` reports distinct source sentences,
documents and exact edits per added rule and split. Repeated compositions from
one sentence therefore do not inflate the reported sentence support.

The completed uniform source pilot produced **76,794 candidate rows across all
21 languages**, including retained parent candidates, from up to 100 parents
per inherited split. All 21 subprocesses succeeded. These are not accepted
pairs or a balanced release. New grammar had distinct-source support in Danish
(2), English (49 subject-case and 2 prepositional), Dutch (4 subject-case and 2
prepositional), Finnish (3), Greek (2), and Spanish (1). Other added grammar had
zero support in this small pilot despite positive parser probes. This is direct
evidence that simple random expansion alone is insufficient.

The subsequent opportunity retrieval found 4,876 existing parent sentences across the 21 languages;
source licensing/generation is running at `linguistic-expansion-v4/opportunity-yield/`.
Do not treat textual matches as grammatical yield. Distinct source support is
recorded in `wiki/artifacts/linguistic-expansion-20261002/source-pilot.json`.

# Completed opportunity pilot and follow-up refinements

All 21 opportunity-generation subprocesses completed successfully, producing
69,061 candidate rows (including retained parents). These are neither audited
nor balanced releases. New grammar now has source support for every language
with an added grammar construction: the Nordic word-order/pronoun contexts,
English articles/pronouns, Dutch pronouns, Finnish/Estonian/Greek case, and all
six Romance mood packs. The source-support receipt is
`wiki/artifacts/linguistic-expansion-20261002/opportunity-pilot.json`.
This closes execution/yield gaps, **not** the requirement for adequate support
in each training and held-out split. Romanian remains particularly weak.

A Romanian follow-up permits noun subjects only with independently unambiguous
lexical number and third-person replacement agreement, rejecting missing or
ambiguous number evidence and coordinated/quantified subjects. This is opt-in
Romanian data; other language packs did not inherit its rule. Together with a
larger retrieval quota (160 rather than 40 per rule), the follow-up yielded
three distinct training sentence supports across the two mood rules, and none
in held-out splits. Do not attribute this difference solely to the guard change.
See `romanian-refinement.json` in the same artifact directory.

Finnish now additionally models internal vowel and consonant quantity errors.
A primary spelling-acquisition study supports consonant doubling as a meaningful
mechanism, not merely arbitrary character noise.[^finnish-quantity] The generator
protects diphthongs and `ng`, preserves token edges, and requires independent
nonword rejection so valid quantity minimal pairs are excluded. No experimental
items or participant data were imported. It produced candidates for 296 source
sentences in the bounded uniform pilot; high yield does not justify letting it
dominate the final mixture. See `finnish-quantity.json`.

Latest combined input inventory:
`la_output/v2/linguistic-expansion-v5/inventory-expanded.json`.
It preserves the 19 unchanged v4 packs and pins the refined Finnish/Romanian
books in v5. The original v4 pilot and receipts remain valid historical runs.
The suite ran 241 tests: 235 passed and six were skipped. No human linguistic
validation or model audit was performed on these additions; no uploads occurred.

[^finnish-quantity]: Marinus et al., published 2021/volume 2022; evidence concerns early Finnish spelling, not an adult error-frequency distribution.
