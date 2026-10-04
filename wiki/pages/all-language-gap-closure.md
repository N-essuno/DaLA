---
type: Reference
title: All-language main-gap implementation and observed support
description: Language-isolated expansion across all 21 languages, corpus support by split, and the distinction between implemented inputs and audited release coverage.
status: draft
generated: {by: codex/gpt-6, at: '2026-10-02T12:38:17+00:00'}
sources:
  - id: inputs
    resource: ../../config/linguistic-expansion/
    title: Language-owned recipes, spelling source checksums and parser probes
  - id: measurements
    resource: ../artifacts/linguistic-expansion-20261002/all-languages/
    title: Compilation, source-support and test receipts
  - id: finnish
    resource: https://universaldependencies.org/fi/feat/Polarity.html
    title: Finnish UD polarity annotation convention
  - id: english
    resource: https://dictionary.cambridge.org/grammar/british-grammar/possessive-pronouns
    title: Cambridge English grammar — possessive pronouns
  - id: french
    resource: https://vitrinelinguistique.oqlf.gouv.qc.ca/21737/lorthographe/elision-et-apostrophe/elision-obligatoire
    title: OQLF obligatory elision
  - id: norwegian
    resource: https://sprakradet.no/godt-og-korrekt-sprak/rettskriving-og-grammatikk/eitt-eller-fleire-ord/
    title: Norwegian Language Council — obligatory versus optional word boundaries
  - id: greek
    resource: https://media.public.gr/Books-PDF/9789605663261-0788086.pdf
    title: Anagnostopoulou and Bousouni-Gkesoura — published spelling reference sample
  - id: tartu
    resource: https://github.com/TartuNLP/estgec/tree/336473caaebcf592fad9ca924960d024e5dd70f2/Tartu_L2_corpus
    title: Tartu L2 human corrections — unsplit rule-development evidence
  - id: estonian
    resource: https://sisu.ut.ee/keeleylesanded/valesti-kirjutatud-sonad/
    title: University of Tartu spelling exercise
---

This supersedes the implementation queue in [the earlier assessment](language-coverage-assessment.md), building on [the priority-language work](priority-language-gaps.md). All 21 languages have been processed. Implementation, observed candidate yield, agent inspection and human linguistic validation are separate claims. No model audit, human validation, upload or replacement of existing releases was performed in this pass. Clean controls remain 50% under the existing release contract.

The shared engine now supports explicit common-noun subjects for verb-person corruption, while retaining the verb's number, tense and other features. Each language supplies its own paradigms and licensing recipe. The new context is configured for all 15 relevant inflecting morphology packs; English, Dutch and the mainland Scandinavian packs retain their own applicable constructions. Coordination, expletives, complex subjects, protected surfaces and syncretic replacements are excluded. Faroese can recover missing person only from an overt noun subject. Finnish can recover a missing positive-polarity feature only where its recipe enables compatible lexical evidence; this reconciles its dictionary with UD's different annotation convention.[^finnish]

| Language | Main implemented response |
|---|---|
| Danish | 246 additional screened spelling mappings; obligatory word boundaries and finite-negation order; disable gender-neutral pronoun substitution and unrestricted fallback in v2; constrain lay/lie and pronoun contexts |
| English | Guarded subject/prepositional pronoun case, sound-based article contexts, possessive determiner versus pronoun slots |
| Dutch | Pronoun contexts plus 20 explicitly listed d-stem present-tense spellings under preceding third-person singular pronouns or simple singular noun subjects; excludes inversion and plural analyses |
| Bokmål | 328 screened spelling mappings; obligatory word boundaries, pronoun case and main-clause negation order |
| Nynorsk | 21 norm-specific screened mappings with Bokmål veto; obligatory word boundaries, pronoun case and main-clause negation order |
| Swedish | 75 screened mappings; obligatory word boundaries, pronoun case and main-clause negation order; accepted joined variants excluded |
| Icelandic | 57 screened mappings; broader verb-person subjects and lexically governed dative case |
| Faroese | 299 screened mappings; broader explicit-noun verb-person contexts despite sparse parser features; existing adjective families included in opportunity retrieval |
| Polish | 238 screened mappings; noun-subject verb person and lexically governed dative recipients |
| German | 88 screened mappings; noun-subject verb person, finite-negation order, dative government including finite perfect constructions |
| French | 198 screened mappings; noun-subject verb person, obligatory subordinate mood, finite auxiliary a/à and obligatory article elision |
| Spanish | 320 screened mappings; noun-subject verb person and obligatory subordinate mood |
| Italian | 62 screened mappings; noun-subject verb person and obligatory subordinate mood |
| Czech | 304 screened mappings; noun-subject verb person, retaining its existing nominal and case-government families |
| Portuguese (pt-PT) | 1,471 screened mappings; noun-subject verb person and obligatory subordinate mood; separate Portuguese standard |
| Finnish | 11 screened mappings; quantity generator protecting diphthongs, case government and restored verb-person applicability |
| Estonian | Language-owned quantity/grapheme generator, 18 screened lexical mappings from educational candidates and unanimous Tartu L2 corrections, postpositional case and lexical verb government, noun-subject verb person |
| Catalan | 107 screened mappings; noun-subject verb person and obligatory subordinate mood |
| Greek | Language-owned orthographic confusions and 12 screened reference spelling pairs; 20 explicit dictionary-screened present paradigms, noun-subject verb person and prepositional case |
| Romanian | 3,419 screened spelling mappings including selected Academy non-diacritic typos; noun-subject verb person, subordinate mood and clitic-licensed relative-object marking |
| Ukrainian | 1,112 screened spelling mappings from its own evidence; noun-subject verb person and explicit-subject dative recipients |

Numbers in this table are additions surviving dictionary screening, not counts of common errors or guarantees of corpus frequency. Existing inputs remain available. Greek and Estonian productive orthography is not presented as observed learner-frequency data. The Estonian public exercise supplies candidate misspellings; its protected answer key was not accessed. These initial correction proposals were supplemented with unanimous single-token human corrections from the unsplit Tartu L2 corpus. This corpus is used only for rule development, never independent evaluation; neither EstGEC-L2 dev/test nor Tartu L1 test annotations were mined. The Greek reference subset excludes proper names, meaning changes, multiword changes and accepted target spellings.[^greek][^estonian]

English possessive edits require an overt noun slot.[^english] French elision uses a closed vowel-initial noun list, rejecting ambiguous onsets and coordination.[^french] Norwegian word-boundary lists distinguish obligatory spacing from accepted alternatives.[^norwegian] The same shared operators use separate per-language data; no cross-language error mappings were imported.

## Observed breadth across inherited splits

The union below deduplicates source sentences across the fixed and targeted pilots. G/S means grammar families / spelling mechanisms. The last column counts families with at least five distinct source sentences **in each** of train, validation and test. This is a pilot diagnostic, not a production quality threshold or a representative frequency estimate. Full per-view reports remain separate.

| Language | Observed G / S | G / S with ≥5 sources in every split |
|---|---:|---:|
| ca | 9 / 7 | 8 / 5 |
| cs | 10 / 6 | 9 / 5 |
| da | 12 / 9 | 7 / 6 |
| de | 13 / 7 | 8 / 4 |
| el | 9 / 8 | 7 / 6 |
| en | 11 / 7 | 10 / 5 |
| es | 9 / 6 | 9 / 6 |
| et | 8 / 8 | 7 / 6 |
| fi | 8 / 7 | 5 / 4 |
| fo | 12 / 7 | 9 / 5 |
| fr | 9 / 9 | 6 / 7 |
| is | 12 / 6 | 11 / 5 |
| it | 9 / 7 | 7 / 6 |
| nb | 10 / 8 | 9 / 7 |
| nl | 9 / 7 | 9 / 7 |
| nn | 10 / 8 | 8 / 8 |
| pl | 12 / 7 | 11 / 5 |
| pt-PT | 9 / 7 | 8 / 7 |
| ro | 10 / 5 | 7 / 4 |
| sv | 10 / 8 | 10 / 7 |
| uk | 10 / 7 | 10 / 6 |

The union contains 386,699 distinct unaudited candidate pairs, including retained prior pairs. It is not a new accepted release. Family-level records include exact edit and document diversity as well as source-sentence counts.

All 21 languages have multiple grammar and spelling families supported in every split. This closes the main absence-of-input and nonapplicability problems at pilot level. It does not make every rare secondary family well populated: German dative government, Faroese adjective number, Finnish lexical verb government, and some subordinate-mood contexts remain thin. Keep those explicit in challenge coverage and obtain more source opportunities during scaling; do not relax grammatical constraints to fill quotas.

## Measurement and remaining release work

The fixed source sample uses 150 inherited parents per split and is separate from targeted retrieval. Targeted retrieval scans up to 30,000 parents per split, seeking up to 60 textual opportunities per grammar/contextual rule. It retains original split assignments and only the preassigned challenge view of held-out documents. Additional lexical spelling retrieval is reported separately. Retrieval is not proof of syntactic applicability: all parents pass through the normal parser and rule guards.

Support reports count distinct sentences, documents, exact substitutions and rule IDs per family/split/view. Multiple compositions from one sentence do not create extra independent sentence support. Small samples establish applicability and expose thin families; they do not establish full-size representativeness or final balanced mixture feasibility.

The Danish inherited data lack recoverable document lineage. Their synthetic unknown-document group puts all test parents outside the targeted challenge view. Do not redistribute these parents between views to manufacture evidence: use the fixed sample for test applicability, and obtain proper lineage before claiming document-disjoint Danish evaluation.

Agent spot inspection of new edits found the intended syntactic contrasts, but also inherited source defects, including Danish `denye` in an otherwise usable parent. Such sources must pass the deferred correctness audit before becoming clean controls. Correct originals are not guaranteed by a licensed corruption. Narrow secondary constructions (for example Finnish lexical verb government) may remain rare even while the language has broad case and verb coverage. They should remain targeted challenge material rather than be inflated by weakening guards.

[^inputs]: Checksummed spelling sources and language-specific linguistic references are recorded with each recipe and compiled rulebook.
[^measurements]: Machine-readable support and compilation receipts; not native-speaker validation.
[^finnish]: Finnish UD marks polarity on the negative auxiliary, unlike positive lexical paradigms.
[^english]: Cambridge distinguishes independent possessive pronouns from determiners before a noun.
[^french]: OQLF explains obligatory elision and exceptions; the implementation uses a closed subset.
[^norwegian]: Språkrådet explicitly separates obligatory spelling, alternatives and meaning-dependent cases.
[^greek]: Selected short word-pair facts from the published reference sample; full reference text is not redistributed.
[^estonian]: Public exercise forms, with independently screened correction proposals and no access to the protected answer key.

Greek reference spelling produced 64 / 42 / 37 distinct sentence supports summed over its new lexical rules (train / validation / test; a sentence can support more than one rule). The first Estonian educational subset had zero hits. The subsequent Tartu L2 extraction retained only 18 mappings after rejecting ambiguous corrections, accepted target words and nonlocal changes. The follow-up produced 75 / 60 / 51 sentence supports summed over lexical rules; these are realized lexical examples, alongside the productive orthographic generators.[^tartu]

[^tartu]: Pinned Tartu L2 corpus (MIT repository), source SHA256 `f26d80edd0fb6129653557b223a104556bc9b6675e8cb4d244e16673934f8f97`. Extraction requires exactly one one-token replacement and agreement across every provided correction. Entire unsplit corpus is reserved for rule development and cannot serve as an independent evaluation benchmark.


## Frozen inputs and verification

The complete input inventory is `la_output/v2/linguistic-expansion-v19/inventory-expanded.json`, also referenced with its checksum by `config/linguistic-expansion/campaign.json`. All 21 final rulebook hashes match their measured versions. Recompile with `scripts.expand_linguistic_inputs` against `la_output/v2/inventory_v3.json`, one language at a time, then assemble the inventory. Per-language JSON recipes and the shared pipeline remain the durable source of truth.

Both 21-language runs completed without failed languages: `all-gap-uniform-v14` (150 inherited parents per split) and `all-gap-targeted-v15` (all retrieved parents, at most 1,200 per split). Follow-ups are `all-gap-uniform-fi15`, `all-gap-spelling-v15`, `el-et-spelling-v16`, `nl-targeted-v17`, and `et-spelling-v18`. All are under `la_output/v2/`. Reports preserve run identities, hashes and distinct source support. The old Finnish uniform result is retained for comparison; the follow-up validates the polarity fix. The latest Dutch challenge result is 27 / 26 / 21 source sentences for d/t, versus 6 / 7 / 1 before noun-subject support.

Automatic verification: **257 tests passed, zero skipped**, including the selection solver tests after installing SciPy in the temporary test environment. `git diff --check` passed. Tests cover language isolation, accepted spelling vetoes, ambiguous corrections, inversion/coordination, missing feature recovery, exact elision offsets and preservation of number. Agent spot inspection is recorded separately; it is not human linguistic validation. Auditing and full-size balanced release generation remain later stages.

## Follow-up: sparse families

The small inventories and secondary-family gaps above are historical. See [the sparse-family follow-up](sparse-family-expansion.md) for the current v26 inputs, stricter applicability, expanded evidence and measured split support. Pilot support still does not establish audited production coverage.
