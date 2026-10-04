---
type: Reference
title: Sparse grammar families and small spelling inventories
description: Language-specific expansion, stricter shared applicability, and measured split support for the remaining sparse families.
status: draft
generated: {by: codex/gpt-6, at: '2026-10-02T21:29:18.593607+00:00'}
sources:
  - id: recipes
    resource: ../../config/linguistic-expansion/
    title: Language-specific grammar constraints and checksummed spelling evidence
  - id: evidence
    resource: ../artifacts/linguistic-expansion-20261002/sparse-families/
    title: Compilation receipts, per-split support, selected examples and automatic tests
  - id: finnish
    resource: https://github.com/giellalt/lang-fin/blob/95147e5db41375c579213d321033e4f04969259a/tools/spellcheckers/test/typos.tsv
    title: Giella Finnish typo observations
  - id: greek
    resource: https://github.com/katkorre/elerrant/tree/129590896d6a422aa9e8c7c3dc3cc9c70c4f89da/GNC
    title: GNC corrections by two annotators
  - id: estonian
    resource: https://github.com/TartuNLP/estgec/tree/336473caaebcf592fad9ca924960d024e5dd70f2/Tartu_L2_corpus
    title: Unsplit Tartu learner corrections
  - id: nynorsk
    resource: https://hdl.handle.net/11250/2780780
    title: Romarheim 2021 learner-writing study
  - id: nynorsk-guide
    resource: https://l10n.no/verktoy/smartare-stavekontroll.html
    title: Explicit Nynorsk spelling corrections
---
# Scope and implementation

This supersedes the sparse-family findings in [all-language gap closure](all-language-gap-closure.md). “Objective agreement” in the request was interpreted as **adjective agreement**, matching the preceding gap assessment. Language data remain isolated; shared parsing, applicability, lexical vetoes and generation remain shared. The final 21-language input inventory is `la_output/v2/linguistic-expansion-v26/inventory-expanded.json`, pinned by `config/linguistic-expansion/campaign.json`. Existing accepted pairs are preserved; 50% clean controls are unchanged. These additions are **unaudited candidates**, not new HF releases.[^recipes]

* **Case government:** German determiner case and lexical dative governors; Finnish partitive objects of individually licensed verbs; Polish dative governors including *towarzyszyć*, *sprzyjać* and *przeszkadzać*; Estonian elative governors including *koosnema*, *tulenema* and *loobuma*. German *geben* requires another overt accusative object, preventing a recipient from becoming a grammatical direct object. Finnish sources require an active indicative clause with a separate subject, and exclude resultative/complement ambiguity.
* **Adjective agreement:** German nominative adjective constraints and explicit weak-declension number contrasts; Faroese lexically disambiguated number, gender and definiteness; French gender licensed by an unambiguous singular determiner. Case-scoped syncretism is opt-in and restricted to the independently established nominative context, never a global relaxation.
* **Subordinate mood:** Expanded individually licensed introducers for Catalan, French and Italian; Romanian closed nonsyncretic indicative targets, with explicit-subject and carefully limited pro-drop paths. Alternate subjunctive readings and missing finite mood features veto targets. Infinitive homographs no longer incorrectly veto a finite replacement. Romanian *ia*, *vrea* and *știe* are excluded because they also have acceptable subjunctive readings.
* **Verb number:** Greek, Czech, Romanian, Italian and pt-PT use explicit, independently number-licensed noun subjects. Ambiguous noun number, coordination and complex subject constructions are rejected. Greek adds dictionary-screened plural forms for the existing twenty authored paradigms.
* **Shared source offsets:** Contracted/expanded parser tokens now retain original source text and wrapped token traversal. This restores valid mood-marker adjacency and attachment checks, notably Catalan *abans que*, without weakening the syntax checks.

## Actual grammar support

Counts are **distinct source sentences**, train / validation / test, in the named focused pilot for each family. They are not composed-pair counts, acceptance rates, or representative corpus frequencies. Original source split assignments and held-out challenge views are retained. Retrieval scans up to 500,000 inherited parents per split, prioritizing lexical opportunities before normal parser/guard evaluation. Complete per-run reports, distinct edits/documents, rule IDs and generation hashes are in the evidence directory.[^evidence]

| Language | Family | Train / validation / test |
|---|---|---|
| el | verb_number_agreement | 18 / 14 / 18 |
| cs | verb_number_agreement | 34 / 27 / 40 |
| pt-PT | verb_number_agreement | 48 / 46 / 53 |
| it | verb_number_agreement | 39 / 36 / 33 |
| ro | verb_number_agreement | 37 / 30 / 23 |
| ro | adjective_case | 12 / 12 / 9 |
| fr | adjective_gender | 75 / 69 / 79 |
| de | adjective_number | 60 / 40 / 59 |
| de | adjective_case | 47 / 35 / 38 |
| fi | verb_governed_case | 31 / 5 / 6 |
| fo | adjective_number | 11 / 10 / 5 |
| fo | adjective_gender | 26 / 26 / 20 |
| fo | adjective_definite | 15 / 13 / 15 |
| ca | subordinate_mood | 273 / 15 / 13 |
| fr | subordinate_mood | 270 / 10 / 24 |
| it | subordinate_mood | 146 / 7 / 13 |
| pl | verb_governed_case | 131 / 20 / 28 |
| et | verb_governed_case | 59 / 8 / 7 |
| de | verb_governed_case | 15 / 5 / 9 |
| ro | subordinate_mood | 85 / 73 / 91 |

Romanian mood now realizes 20 / 16 / 18 distinct lexical substitutions by split (28 across the union), rather than relying mainly on *fie → este*. All targeted grammar families now have observed support in all three splits. **Depth remains limited** for German and Finnish government, Faroese adjective number, and some Estonian/Italian held-out contexts. Five examples are a diagnostic floor, not sufficient evidence that production coverage is broad. During scaling, retrieve additional correctly licensed sources and assess document/lemma concentration; do not weaken constraints to meet a quota.

## Sourced spelling inventories

These counts cover the screened lexical additions in the expansion, excluding productive character generators and legacy mappings. They measure available distinctions, not error prevalence.

| Language | Before → after | Distinct lexical edits realized, train / validation / test |
|---|---:|---:|
| Finnish | 11 → 142 | 104 / 67 / 64 |
| Estonian | 18 → 222 | 162 / 109 / 105 |
| Greek | 12 → 75 | 64 / 45 / 48 |
| Nynorsk | 21 → 36 | 28 / 20 / 20 |

Finnish uses pinned typo observations, excluding malformed/ambiguous rows. Greek requires agreement between both GNC annotators on isolated spelling/accent edits. Estonian expands extraction to isolated one-token edits inside multi-error sentences: unchanged neighbouring tokens, unique source occurrence, and agreement across every annotator at the same source position. Both unsplit learner corpora are reserved entirely for rule development and cannot be independent evaluation benchmarks. No held-out EstGEC evaluation annotations were mined.[^finnish][^greek][^estonian]

Nynorsk supplements the existing explicitly Nynorsk Støfring examples with cited learner-study errors and explicit localization-guide corrections. Agent-normalized corrections are labelled as such in the evidence; they are not presented as verbatim annotated sentence pairs. Dictionary screening accepts the proposed correction, rejects accepted target spellings, and also vetoes Bokmål words to avoid learning standard conversion. The result is still a modest inventory: no invented “observed” errors were added to inflate it.[^nynorsk][^nynorsk-guide]

All four retain unique correction targets and local edit-distance screening. Giella's purported Nynorsk typo templates containing Sámi and LibreOffice's Greek symbol substitutions were rejected as unsuitable evidence. Source hashes, licensing/provenance and reproducible extraction recipes are recorded in `spelling-sources.json` and `sparse-spelling-recipes.json`. Finnish's source is GPL-3.0-or-later; source attribution and license obligations must remain with redistributed evidence. Repository licenses do not replace checking corpus attribution.

## Verification and limits

**Automatic checks:** 268 tests passed, zero skipped; `git diff --check` passed. Regression coverage includes independent number evidence, governed-object requirements, German double-object safety, Romanian alternate-mood rejection, finite/infinitive ambiguity, contraction offsets, marker attachment, and unanimous isolated spelling edits. Successful tests verify the implementation checks, not linguistic precision.

**Agent inspection:** Selected edits were inspected across every targeted family. Many exhibit the intended contrast, such as Finnish *kuuntelevat esitystä → esitys*, French *pour que … aboutisse → aboutit*, and Catalan *abans que … acabi → acaba*. Inspection also found source-quality and parser risks: Faroese heading/body concatenation (*Møguligt álit i dag …*), title-like phrases, and a Romanian number candidate whose apparent noun subject may instead be a predicative complement (*Ajunge … ministru*). These are reasons to retain source-correctness and corruption audits, not evidence of acceptance. The saved samples are diagnostic examples, not a gold set.

**Human linguistic validation:** none performed. **Model audit:** deferred as requested. Full-size balanced generation, audit acceptance, and observed production/split concentration remain unmeasured for these additions.

### Superseded exploratory evidence

All old files are retained. Romanian v21 exploratory pro-drop rules were unsafe and are excluded from the final inventory. German government candidates from v22/v23 predate the separate-accusative-object guard for *geben*; they must not be promoted. The support table uses fresh `de-case-pilots-v25` for German government. Other candidates from older pilot runs require regeneration/revalidation under the pinned final inputs before any release; reports are family-specific diagnostic evidence, not a manifest for promotion. Mood support uses the surface-offset-fixed v24 runs and the final Romanian v26 run.

[^recipes]: Compiler inputs keep per-language controllers, paradigms and cited sources separate from reusable context algorithms.
[^evidence]: Receipts distinguish compilation, source opportunity, actual candidate support, agent inspection and linguistic validation.
[^finnish]: Giella Finnish typo TSV, pinned commit and checksum in the preparation recipe.
[^greek]: GNC paired annotation spreadsheets, pinned commit, both raw checksums verified before preparation.
[^estonian]: Tartu L2 unsplit corpus; isolated edit extraction requires unanimous alignment and unchanged context.
[^nynorsk]: Romarheim learner-writing study; explicit provenance and normalization status retained per candidate.
[^nynorsk-guide]: Explicit corrections from the Nynorsk localization guide; accepted alternatives screened out.

## Reproduction

Rebuild each language from the unexpanded `la_output/v2/inventory_v3.json` into a fresh shared output directory using `scripts.expand_linguistic_inputs --language CODE`. After all 21 complete, use that command's `--assemble-inventory` mode. Never feed an already expanded inventory back into compilation. The mixed v26 snapshot records the exact per-language compilation receipt used in this campaign.

For targeted grammar opportunities, run `scripts.find_linguistic_opportunities` with `--all-grammar --families FAMILY ...`, then `scripts.run_dala_v2_pilots` on its emitted inventory. `scripts.report_family_support` produces the per-split diagnostic report. The source inventories and generation commands are retained in each pilot's individual receipt; those receipts, rather than aggregate campaign files from parallel runs, identify completion.

Rebuild Finnish, Greek and Nynorsk lexical evidence with `scripts.prepare_sparse_spelling --language CODE --output FRESH_FILE`; Estonian uses `scripts.prepare_estonian_spelling --output FRESH_FILE`. These verify the pinned local source files and retain provenance. Dictionary screening occurs during compilation, not merely during extraction.

## Follow-up

See [government depth and source-risk fixes](government-depth-and-source-risks.md) for the v29 inputs, stronger source support, 42 Nynorsk mappings, known-source quarantine and counts excluding preserved historical candidates.
