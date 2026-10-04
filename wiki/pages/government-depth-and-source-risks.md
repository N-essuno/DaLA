---
type: Reference
title: Government depth, Faroese agreement and source-risk fixes
description: Expanded case-government patterns, bounded Faroese agreement, sourced Nynorsk errors, and quarantine of known source/parser risks.
status: draft
generated: {by: codex/gpt-6, at: '2026-10-03T03:59:14.056577+00:00'}
sources:
  - id: inputs
    resource: ../../config/linguistic-expansion/campaign.json
    title: Current mixed v29 language inputs and policy
  - id: evidence
    resource: ../artifacts/linguistic-expansion-20261003/
    title: Newly generated support, parser regressions, tests and generation receipts
  - id: german
    resource: https://www.kulturkaufhaus.de/annot/564C427C7C66326263323438626162303534393564386165666131353931323963306636347C7C504446.pdf?sq=1
    title: Duden Deutsch als Fremdsprache, appendix p.264 (PDF p.23), dative governors
  - id: finnish
    resource: https://kielitoimistonohjepankki.fi/ohje/objekti-han-luki-kirjaa-kirjan-milloin-partitiivi-milloin-ei/
    title: Kotus object-case requirements and valid alternatives
  - id: finnish-government
    resource: https://www.jkorpela.fi/rektio/taulukko.html
    title: Korpela Finnish government descriptions
  - id: estonian
    resource: https://sonaveeb.ee/search/lite/est/vastama/1/est
    title: EKI government dictionary; individual entries cited in the language recipe
  - id: faroese
    resource: https://mtd.setur.fo/files/parole_documentation.pdf
    title: Faroese PAROLE adjective and predicate documentation
  - id: nynorsk
    resource: https://ojs.novus.no/index.php/MOM/article/download/1800/1784/2415
    title: Eiksund 2020, observed errors in Nynorsk learners' writing
  - id: nynorsk-romarheim
    resource: https://hdl.handle.net/11250/2780780
    title: Romarheim 2021, additional explicitly reported Nynorsk errors
---
# Result

The [previous sparse-family work](sparse-family-expansion.md) is extended with deeper government coverage, simple Faroese predicative agreement, six additional screened Nynorsk spellings, and source/parser safeguards. The current inventory is `la_output/v2/linguistic-expansion-v29/inventory-expanded.json`. The shared pipeline, existing accepted files, original splits and **50% clean controls** are preserved. No model audit or HF upload was performed.[^inputs]

## Case government

* **German:** 4 → 14 licensed governors. New controllers include *danken, folgen, gefallen, ähneln, gratulieren, antworten, begegnen, entsprechen, widersprechen, zustimmen*. Both nominal/pronominal and determiner-case paths retain the separate-subject and ambiguity guards. *Geben* still requires a separate accusative object. Duden documents the dative constructions; the recipe separately cites DeutschAkademie for *ähneln*.[^german]
* **Finnish:** 9 → 26 governors across three case patterns. The partitive-object list expands to 20; three elative governors (*riippua, koostua, johtua*) and three illative governors (*osallistua, keskittyä, tutustua*) add distinct constructions. The partitive-to-nominative path remains singular with an active indicative controller and separate nominative subject. Resultative/complement restrictions remain; alternative valid case constructions are not swapped into one another.[^finnish][^finnish-government]
* **Estonian:** 5 → 12 governors across two patterns. Elative government adds *keelduma, hoiduma, hoolima*. Allative government adds *vastama, kuuluma, meeldima, reageerima*. Each is evidenced separately in EKI, independently of Finnish. Case and dependency constraints identify the intended complement.[^estonian]

## Observed support

These are distinct source sentences supporting **new compositions**, after the current source quarantine, in train / validation / test. Preserved prior pairs are excluded from these counts. They are diagnostic support, not audit acceptances or natural error frequencies. Both the licensed vocabulary and the retrieval allowance increased, so the before/after counts cannot isolate the causal effect of rule expansion alone.[^evidence]

| Language | Family | Train / validation / test |
|---|---|---|
| de | verb_governed_case | 129 / 23 / 28 |
| fi | verb_governed_case | 663 / 46 / 87 |
| et | verb_governed_case | 411 / 24 / 26 |
| fo | adjective_number | 23 / 20 / 16 |
| fo | adjective_gender | 46 / 50 / 37 |
| fo | adjective_definite | 23 / 20 / 25 |

Finnish realizes 295 / 39 / 53 distinct government substitutions; Estonian 133 / 21 / 23; German 13 / 9 / 9. The smaller German lexical substitution inventory reflects recurring case forms such as determiners and pronouns, not the number of governing verbs. Rule-level, document-level and edit-level counts remain in `support.json`. This addresses the identified narrow government inputs and demonstrates stronger split support; it does not establish audited production precision.

## Faroese, to a reasonable extent

New adjective-number and adjective-gender rules cover simple nominative predicates with an explicit noun subject and one licensed finite copula. They require independent lexical subject features and reject replacement forms with a valid original-feature reading. There is no predicative definiteness conversion. Predicative yield is modest; most adjective coverage remains attributive. Parser ambiguity is a real limit and was not relaxed to fill quotas.[^faroese]

The final table excludes inherited candidates and quarantined sources. This is stricter than some earlier pilot summaries, which included retained prior pairs. The original retained records remain available separately; membership in a candidate pool is not proof of current syntactic licensing.

## Nynorsk observed spelling

Screened lexical additions increase **36 → 42**. New correct → incorrect mappings are *ingenting → inganting*, *klassefest → klassafest*, *spøkelse → spøkalse*, *vatn → vaten*, *spelar → spillar*, and *areal → arial*. They come from explicit Nynorsk learner-error evidence, with agent normalization labelled where applicable. No Bokmål error list was imported and no synthetic variants were labelled observed.[^nynorsk][^nynorsk-romarheim]

The current spelling pilot realizes **32 / 23 / 23** distinct substitutions, supported by **1,444 / 611 / 561** source sentences. This remains a modest attested inventory; productive spelling generators supply additional mechanisms separately. The new evidence underwent the existing unique-correction, edit-distance, Nynorsk dictionary and Bokmål veto checks. Source PDF pages, raw checksums and preparation recipes are pinned. The Eiksund article's substantive learner corrections were used; corrupted PDF table text and phonetic interview transcriptions were not treated as written errors.

## Known source/parser risks fixed

1. **Romanian false noun subject:** The reproduced *Ajunge … ministru* parse attaches a preposition to the alleged subject. Both the source gate and nominal agreement licensing now reject the case-marked subject structure. A normal authored Romanian sentence still passes source admission.
2. **Faroese merged heading/body:** The known *Møguligt álit í dag Fundurin …* example gives the adjective *drúgvur* a noun-subject parse. The Faroese source gate rejects noun subjects supported only as adjectives by its lexicon. This is conservative rejection, not a parser retraining claim.
3. **Faroese title-like names:** Adjective edits are blocked before an internally capitalized nominal head, protecting the reported *Heiti Stólurin* phrase. The original title-like source is also quarantined from future selection/export to cover preserved historical edits.
4. **Known bad sources:** The Danish merged word *denye*, Faroese heading/body concatenation, Romanian ambiguous parse, Faroese title-like source, and a newly inspected Faroese source ending at a suspected truncated date (`15.`) are pinned in language-specific quarantine reviews. Originals/old datasets are not deleted. The suspected date is an exact-source quarantine, not a claim that all numeric sentence endings are invalid.

Reviews carry agent-inspection provenance. The shared assembly command accepts `--source-reviews config/linguistic-expansion/source-reviews/current.json`; it verifies language identity and checksums. The final inventory uses this bundle. Generation and existing selection/export gates read the same reviews, so preserved historical candidates cannot reintroduce these known sources into a new release.

## Document separation and scale

Document-disjoint evaluation reduces leakage from adjacent passages, repeated wording and document-specific context. It helps measure transfer to unseen sources. It does **not** prevent all topical overlap or all near-duplicate documents, and it is not required merely to produce useful training pairs. Missing Danish lineage remains a limitation on strong evaluation claims; it did not block these expansions.

Thin families can scale with production volume when there are more independent applicable sentences. Small pilot counts alone are not proof of a missing grammar rule. However, these opportunity searches already traverse large inherited source pools and fixed held-out challenge views. A larger output target can otherwise just produce more compositions from the same few sentences. The right checks are distinct sources, documents, lexical substitutions and governing constructions, followed by final mixture concentration—not raw pair counts. Targeted retrieval is deliberately not a representative sample.

## Verification and reproduction

Automatic verification: **273 tests passed, zero skipped**; `git diff --check` passed. Tests cover the new source guards, title protection, predicative ambiguity, source-review hash/language isolation, and document-preserving sharding. Real-parser regression results are saved separately. Agent spot inspection covered new case contrasts, predicative adjectives and spelling additions; this is not human linguistic validation. Model audits remain deferred.

`scripts.run_sharded_dala_v2_pilots` partitions already selected parents by document while retaining original split labels and delegates to the existing generator. Faroese used 16 shards; Finnish and Estonian used 8 each. All intended language generation shards completed successfully. The initial launcher also attempted languages absent from its inventory because it omitted `--languages`; those calls failed before generating data. The wrapper is fixed and regression-tested. Original failure receipts are retained, and `*-completion.json` explicitly reconciles them against the successful intended-language receipts rather than claiming the initial launcher exited successfully.

German's v27 generation has the same rule definitions as its v28 pinned book; v28 adds the Duden reference metadata. Faroese uses v28 rules/source guards; Finnish and Estonian use v28 expanded case patterns; Nynorsk and Romanian use v27 additions/guards. v29 adds the final source-review bundle. Final support filters known exclusions and counts only `candidate_origin=new_composition`.

Rebuild language packs from `la_output/v2/inventory_v3.json` into a fresh output directory, then assemble with the source-review bundle. Do not compile on top of expanded inventories. Rebuild Nynorsk evidence with `scripts.prepare_sparse_spelling --language nn --output FRESH_FILE`; raw evidence checksums are verified. Preserve the source preparation and compilation receipts. Current hashes are recorded in the artifact manifest.

[^inputs]: Campaign points to a checksummed 21-language inventory and keeps the existing selection policy.
[^evidence]: Distinct candidate supports, exact run identities, and separately labelled agent inspection; no accepted-release claim.
[^german]: Duden dative-governor table, plus the separately cited grammar source for *ähneln*; no example sentences were copied into the training source corpus.
[^finnish]: Kotus explicitly discusses valid alternatives and resultative contexts; the corruption guards retain the relevant restrictions.
[^finnish-government]: Finnish-specific government descriptions; no Estonian patterns were copied into Finnish.
[^estonian]: EKI's individual government entries are linked in `et.json`.
[^faroese]: Faroese-specific adjective documentation, supplemented by the cited comparative syntax handout in `fo.json`.
[^nynorsk]: Eiksund 2020, explicit written-error examples in Nynorsk, PDF pp.22–23.
[^nynorsk-romarheim]: Romarheim 2021, additional explicit errors, including the discussion on PDF p.32; agent normalization is labelled.
