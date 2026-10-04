---
type: Evaluation
title: Coverage and improvement priorities across 21 DaLA languages
description: Observed linguistic families, spelling mechanisms, concentration, source and audit limitations, and prioritized follow-up work.
status: draft
generated: {by: codex, at: '2026-10-02T06:21:52+00:00'}
---
# Scope and evidence

This assessment separates implemented inventory, realized training exposure,
linguistic breadth, and evidence of correctness. It does not rank languages by
native-speaker precision: comparable independent human evaluation is absent.
The priorities below are agent assessments of measured coverage gaps.

The primary input is HRM-Text's 2026-10-02
`docs/reports/dfm12_error_composition.json`, accompanying page 2 of
`dfm12_training_composition_report.pdf`. Its SHA256, recorded family counts,
observed rule IDs, definitions and derived values are preserved in
[metrics.json](../artifacts/language-coverage-20261002/metrics.json).
[metrics.csv](../artifacts/language-coverage-20261002/metrics.csv) is the compact
machine-readable table. Reproduce with:

```sh
python scripts/report_language_coverage.py /work/mimir/HRM-Text/docs/reports/dfm12_error_composition.json wiki/artifacts/language-coverage-20261002
```

Supporting evidence is the checked-in language profiles, English and Dutch
rulebooks, released twelve-language `metadata/generation-rules.json`, and the
linked project reviews below. This is a new analysis of existing records, not a
fresh recount of every training row or a new linguistic audit.

# How to read the comparison

* Grammar families are distinct recorded linguistic labels, not rule IDs or
  all phenomena of a language. Languages genuinely differ in which categories
  apply. Equal family counts are not a design goal.
* Spelling `L + C` means observed lexical mapping IDs plus productive character
  mechanisms. Zero L means no dedicated lexical mapping IDs were observed, not
  that the generators cannot produce common mistakes. Character substitution
  parameters can be language-specific without being attested error frequencies.
* Spelling percentage divides spelling edit occurrences by all recorded DaLA
  edit occurrences. It excludes clean controls and unknown annotations. English
  can contribute two edits per sentence. These are not percentages of all DFM12
  rows or estimates of naturally occurring errors.
* A family with a few dozen examples is technically present but fragile. We
  flag counts below 1,000 for inspection, not as a universal adequacy threshold.
  Lemma, context and document diversity matter alongside counts.
* Danish's spelling dictionary is bundled in one ID: 45 configured mappings;
  66 exact observed edit pairs collapse to 41 lowercase pairs in the inspected
  raw correction records. Its L figure below is those 41, not 41 rule IDs.

The PDF correctly counts observed producer IDs, but they are not comparable
units across implementations. English has 69 observed lexical spelling IDs plus
three character generators, rather than 72 observed lexical mappings. Its
configured lexical inventory is 72. German has 44 observed lexical IDs out of
47 configured; Czech 42 out of 50. Ukrainian has two. Dutch has 47 observed
lexical IDs plus three character generators.

This overview also expands the PDF's grammar taxonomy for Dutch:
`demonstrative_agreement`, `possessive_agreement`, `relative_pronoun_agreement`
and `verb_dt` are explicit targeted linguistic families. They account for 5,107
recorded edits left unclassified by the report's allowlist. Dutch therefore has
eight observed grammar families, not the impression of five given by its
grammar-rule-ID column. Danish `flip_far_for` is kept separately as a
real-word confusion (50,889 edits); its 12 grammar families plus this confusion
explain the earlier count of 13 targeted non-dictionary rules.

# All-language assessment

"Good core" is relative to our current coverage, not a certification of complete
grammar or realistic error frequencies. "Targeted" means useful existing
coverage with specific material weaknesses. "Priority" means a conspicuous
coverage or concentration problem should be addressed before adding bulk.

| Language | Assessment | Grammar families | Spelling L + C | Spelling % | Most valuable next step |
|---|---|---:|---:|---:|---|
| Danish | Targeted; quality first | 12 + real-word confusion | 41 + 0 | 3.4 | Reaudit source correctness and generic fallback; expand attested spelling beyond the fixed dictionary |
| English | Targeted; grammar breadth | 6 | 69 + 3 | 73.4 | Add guarded article/preposition/possessive constructions from error evidence; retain lexical spelling preference |
| Bokmål | Good core | 8 | 0 + 5 | 24.8 | Add attested spelling and compound errors; extend contextual syntax while protecting accepted variants |
| Nynorsk | Good core | 8 | 0 + 5 | 52.7 | Add Nynorsk-specific observed errors; preserve normative alternatives and separation from Bokmål |
| Swedish | Good core | 8 | 0 + 5 | 16.3 | Add observed spelling, compound-boundary errors and guarded word-order constructions |
| Icelandic | Good core | 12 | 0 + 5 | 39.9 | Enrich finite-person contexts (353 edits); mine categorized spelling evidence and deepen case government |
| Faroese | Targeted; scarce contexts | 12 | 0 + 5 | 48.2 | Improve sources and rare adjective families before increasing volume; obtain standard-aware review |
| Polish | Good core | 11 | 0 + 5 | 19.5 | Recover pronoun-case contexts (45 edits), strengthen verbs, add observed orthographic errors |
| German | Targeted; imbalanced | 11 | 44 + 3 | 55.7 | Expand adjective/case and verb-form contexts; determiner gender is 54% of grammar edits |
| French | Good core | 8 | 0 + 3 | 57.8 | Add observed spelling, contextual homophone/elision rules, and more adjective-gender contexts |
| Czech | Targeted; missing depth | 10 | 42 + 3 | 55.8 | Recover finite-person contexts (52 edits), strengthen verbs, retain case coverage and attested spelling |
| Dutch | Priority; concentrated | 8 | 47 + 3 | 50.5 | Broaden sources and grammar opportunity: article gender is 86% of grammar, d/dt only 31 edits |
| Spanish | Priority; nominal-heavy | 8 | 0 + 3 | 18.1 | Recover verbs and add attested orthographic errors; 97% of grammar is nominal agreement |
| Italian | Priority; nominal-heavy | 8 | 0 + 3 | 33.1 | Recover verbs (175 person edits), then context-specific constructions and attested spelling |
| Portuguese, pt-PT | Priority; nominal-heavy | 8 | 0 + 3 | 40.0 | Expand pt-PT sources beyond parliamentary prose, verbs and attested pt-PT spelling; retain variety separation |
| Catalan | Priority; nominal-heavy | 8 | 0 + 3 | 23.8 | Recover verbs (238 person edits), then language-specific orthography and clitic constructions |
| Greek | Priority; almost no verbs | 8 | 0 + 3 | 37.0 | Recover finite-number/person contexts (188/136 edits); add observed orthographic error evidence |
| Romanian | Priority; narrow grammar | 8 | 0 + 3 | 60.8 | Expand verb and case contexts and observed spelling; 97% of grammar is nominal agreement |
| Finnish | Priority; spelling-heavy | 6 | 0 + 3 | 79.6 | Broaden beyond local agreement to licensed case government and verb constructions; add observed spelling |
| Estonian | Priority; spelling-heavy | 6 | 0 + 3 | 83.0 | Same coverage diagnosis as Finnish, but develop independent Estonian rules and evidence |
| Ukrainian | Priority; spelling-heavy | 9 | 2 + 3 | 74.5 | Increase grammar opportunities and observed spelling inventory; only two lexical error IDs survive |

Suggested new constructions are research/development targets, not already
validated corruption templates. No language should receive another language's
surface patterns or grammar constraints merely because it belongs to the same
group. Article/preposition replacement, word order, clitics and real-word
confusions especially require context and accepted-alternative checks.

# What the family counts hide

The following are counts in the report's sampled annotated correction exposure,
not all-split release counts:

| Language | Underrepresented families or concentration |
|---|---|
| Dutch | Relative pronoun 37; d/dt 31; possessive agreement 847; article gender 151,197 of 175,189 grammar edits |
| Greek | Verb number 188; person 136; nominal agreement 99.83% of grammar |
| Czech | Verb person 52; verb number 1,211; adjective case alone 47.94% of grammar |
| Icelandic | Verb person 353 despite 206,452 grammar edits overall |
| Polish | Pronoun case 45; verb number 2,546; person 1,803; nominal agreement 85.79% |
| Faroese | Adjective number 115; definite 181; gender 216; case 577 |
| German | Determiner number 500; perfect/participle form 505; adjective number 906; adjective case 931 |
| Spanish / Italian / Catalan | Verb person 364 / 175 / 238; nominal grammar shares 96.99% / 96.64% / 95.04% |
| pt-PT / Romanian | Nominal grammar shares 95.79% / 96.61%; participle form 782 in pt-PT and adjective case 695 in Romanian |

A finite-person rule can have low yield because the clean context is rare,
subjects are implicit, vocabulary is narrow, parser features are missing,
another rule wins selection, or screening rejects candidates. These are
different problems. Diagnose the configured → eligible → selected → accepted
stages before adding duplicate rules or weakening a guard. The earlier Czech
pilot had zero retained person examples; production recovered 52, so the gap
has changed from absence to very low exposure.

# Spelling relevance and fallback

The strongest attested lexical spelling infrastructure is currently English,
Dutch, German and Czech, with the smaller historical Danish dictionary. Most
other languages obtain all their spelling diversity from three or five nonword
mechanisms. This creates many different corrupt strings, but it does not show
coverage of frequent learner/native mistakes or plausible distributions.
Ukrainian's two observed lexical mappings are too small to change that diagnosis.

For the six northern/Polish languages, five mechanisms are internal deletion,
transposition, repeated-consonant insertion, doubled-consonant omission, and
configured character substitution. The twelve-language expansion uses three:
internal deletion, transposition, and configured character substitution. English
and Dutch instead use transposition, consonant repetition and undoubling.

Attested lexical errors should be distinguished from productive nonword errors,
real-word confusions, diacritic/orthographic errors, and word-boundary errors.
The latter mechanisms need separate evidence and evaluation: a dictionary veto
alone cannot establish that a real-word substitution or split is wrong in context.
More lexical entries alone will not make the generated distribution realistic;
measure their realized share and dominance by word, lemma and source.

Only English and Danish currently have explicit token deletion/swap fallback
in the compared packs. English uses narrow syntactic guards; the other
morphology packs generally prefer grammar and then spelling. Their high spelling
share is therefore not evidence that a generic deletion fallback is needed.
English's observed fallback is itself skewed: 154 auxiliary deletions versus
23,271 article/noun swaps. Investigate opportunity and selection before assuming
that both mechanisms supply substantial coverage.

Do not copy broad Danish random deletion/swap into the other languages. A
historical 100-pair [agent comparison](language-quality-comparison.md) found
valid-preserving/uncertain corruptions and formatting problems in the Danish
sample, alongside erroneous originals. It predates the later accepted-only
exports and is not an estimate of their current precision. The relevant lesson
is to evaluate deletion/swap as linguistic constructions, preserve meaning and
formatting, and abstain when invalidity is uncertain.

# Practical next sequence

1. **Recover existing grammar coverage first.** Prioritize Dutch, Greek,
   Czech person agreement, Faroese adjective families, Icelandic person
   agreement, and Polish pronoun case. Inspect stage counters and rejected
   examples, retrieve genuine clean contexts, and add held-out checks. Use soft
   coverage priorities on available validated candidates, not forced quotas or
   duplicated sentences. Preserve a naturally sampled evaluation slice.
2. **Broaden narrow grammar.** Finnish and Estonian currently cover local
   adjective/determiner case/number and finite agreement, not broad government
   or clause syntax. Ukrainian needs more grammar opportunities. Romance
   packs need verbs and language-specific constructions beyond nominal changes.
   Shared code may express new constraints; licensing inputs remain separate.
3. **Add observed spelling evidence.** Prioritize languages with zero/two lexical
   mappings, with training-only categorized errors and normative usage evidence.
   Confirm correct-side quality and reject accepted variants. Preserve natural
   counts separately from curated advice; do not invent corpus frequencies.
   Resource availability is documented in [European priorities](european-language-ranking.md),
   [CPU expansion](european-cpu-expansion.md), and
   [six-language expansion](six-language-expansion.md). Retrieval and validation
   are still required before treating a resource as a usable corruption pack.
4. **Address source diversity and precision.** Dutch is entirely formal public
   administration/legal prose in the referenced release; pt-PT uses Europarl;
   the other eleven expansion languages primarily use Wikipedia. Broader modern
   prose should increase contexts and deployment relevance. Keep document
   splits, benchmark isolation, licensing and standard separation. Faroese's
   smaller source pool should not be padded to satisfy the large-language target.
5. **Validate relevance, not only invalidity.** Obtain independent native review
   stratified by family, mechanism and source, plus a random sample. Rate original
   correctness, injected invalidity, meaning preservation, and plausibility of
   the mistake separately. Maintain clean adversarial controls containing valid
   alternatives. Automated pass rates are selection outcomes, not precision.
6. **Evaluate additions before scaling.** Track distinct lemmas and documents,
   effective substitution diversity, per-family precision and error detection/
   correction on an independent held-out error set. Do not mine that evaluation
   set for templates. Add multi-error examples only after single-family behavior
   is reliable; most packs intentionally generate one edit, English allows two.

No fixed spelling/grammar ratio is proposed. The percentages diagnose where
coverage comes from; they do not establish an optimal training mixture. Nor is
more fallback an independent objective. Abstention is preferable to padding
with corruptions that may leave a sentence correct.

# Validation and limits

Automatic checks verify the 21-language summary, observed rule categorization,
percentage arithmetic, source-report checksum and selected release-family
inventories. The report's categories and error-count bins were checked in the
preceding investigation. These do not verify linguistic correctness.

The [audited releases](audited-release-integration.md) use different audit units:
the twelve newer languages passed a canonical-pair audit; the earlier eight
non-Danish releases were admitted per task row; inherited Danish has separate
provenance. Do not compare their pass rates as if they used one calibrated
cross-language human evaluation. The current assessment includes no new native
validation and makes no claim about downstream causal gains.
