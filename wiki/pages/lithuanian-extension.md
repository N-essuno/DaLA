---
type: Reference
title: Lithuanian DaLA extension
description: Language-isolated Lithuanian grammar and spelling inputs, CPU pilot, and production limits.
status: draft
generated: {by: codex/gpt-6, at: 2026-10-03T06:07:18+00:00}
sources:
  - id: ud
    resource: https://universaldependencies.org/lt/
    title: Universal Dependencies for Lithuanian
  - id: alksnis
    resource: https://github.com/UniversalDependencies/UD_Lithuanian-ALKSNIS/tree/84a9ef5fa9553e54870ec92f69f8f3b785abd410
    title: Pinned ALKSNIS training source, CC BY-SA 4.0
  - id: lexical
    resource: https://github.com/unimorph/lit
    title: Lithuanian descriptive paradigms, CC BY-SA 3.0 according to upstream README
  - id: gec
    resource: https://github.com/LukasStankevicius/Towards-Lithuanian-Grammatical-Error-Correction
    title: Published Lithuanian synthetic corruption code
  - id: observed
    resource: https://etalpykla.lituanistika.lt/object/LT-LDB-0001:J.04~2016~1503639743001/J.04~2016~1503639743001.pdf
    title: Kačiuškienė 2016, observed university student errors, page 276
  - id: wikipedia
    resource: https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.lt
    title: Pinned Lithuanian Wikipedia snapshot
  - id: blkt
    resource: https://huggingface.co/datasets/VSSA-SDSA/LT_AI_BLKT
    title: General Lithuanian Corpus, potential supplementary source
  - id: cases
    resource: https://aclanthology.org/2026.loreslm-1.32/
    title: Evaluating Large Language Models on Lithuanian Grammatical Cases
  - id: dictionary
    resource: https://github.com/wooorm/dictionaries/tree/8cfea406b505e4d7df52d5a19bce525df98c54ab/dictionaries/lt
    title: Pinned Lithuanian Hunspell dictionary
---
# Current expansion

The latest candidate profile is `la_output/resources/lithuanian-extension-v7/lt/profile.json`.
See the gap-expansion evidence below; earlier profiles and pilots are retained as history.

# Implemented inputs

Lithuanian now reuses the existing MorphologyPack, lexical converter, inflection
compiler, annotated/live parser adapter, dictionary checker and pair builder.
No shared generation code was forked. Its definitions and lexical resources are
isolated from Latvian and the other languages.

`config/european/lt.json` defines 11 grammatical rules across 9 families:
adjective and determiner number/gender/case, finite verb number/person agreement,
and preposition case with separate genitive, instrumental and accusative
controllers. Government replaces the licensed case with nominative, rather than
switching between potentially licensed oblique cases. Finite agreement requires
explicit first/second-person subjects; third-person number syncretism is not used.
The shared compiler retains ambiguity vetoes and the dictionary independently
checks replacement words.[^ud]

There are three spelling mechanisms: internal deletion, internal transposition,
and Lithuanian character confusions including nasal vowels, vowel length and
caron letters. These are **synthetic, dictionary-screened nonwords**, not observed
Lithuanian correction pairs or measured error frequencies. The published GEC
code provides methodological evidence for the language-specific confusion groups.
Its `typos.py` defaults to English GitHub errors: those probabilities are
explicitly not imported as Lithuanian evidence.[^gec][^dictionary]

The bounded training source is ALKSNIS UD training only: 2,341 sentences, 2,302
eligible before parser and sentence screening. No official UD development/test
text was mined. Source-annotated documents are preserved.[^alksnis]

The initial training-only morphological inventory left verb number inactive.
Pinned Lithuanian UniMorph descriptive paradigms, restricted to training lemmas,
activate it without lowering the compiler's three-attestation threshold. The
shared converter retains 2,553 analyses with unknown tags for ambiguity vetoes;
8,769 analyses are generation-eligible. These resources are descriptive rather
than normative, and Hunspell screening remains required.[^lexical]

# Reproduction and evidence

```
/tmp/dala-six-venv/bin/python -m scripts.prepare_lithuanian_extension
/tmp/dala-six-venv/bin/python -m scripts.run_european_pilots \
  --languages lt --run-id lithuanian_extension_lexical_v3 \
  --profile-root la_output/resources/european-expansion/lithuanian_extension_v3 \
  --workers 1 --max-documents 2000
python -m pytest -q tests/test_lithuanian_extension.py
```

Preparation defaults to a versioned output and deliberately refuses to overwrite
an existing expanded directory; pass a new `--run-id` to rebuild. Add
`--live-parser` to download and checksum the CPU Stanza ALKSNIS models.

Final diagnostic profile:
`la_output/resources/european-expansion/lithuanian_extension_v3/lt/profile.json`.
Rulebook and resource receipt are alongside it. Live parser settings are at
`la_output/resources/european/lt/live-parser-settings.json` (five model files,
Stanza 1.11.0). A three-sentence CPU live-parser smoke check produced verb number/person, determiner gender/case and preposition-case candidates; these candidate-level checks are not model audits. [Smoke evidence](../artifacts/lithuanian-extension-20261003/live-parser-smoke.json). `live-profile.json` alongside the expanded profile selects the
shared CPU live parser; it still needs a production source adapter/config.

The CPU pilot parsed 2,059 sentences and produced **413 locally screened pairs**
from 38 documents: 394 train, zero validation, 19 test. All 14 rules were
represented; 146 pairs have grammar edits and 267 spelling edits. Grammar counts:
adjective case 32, gender 10, number 15; determiner case 30, gender 19, number 18;
preposition case 17; verb number 3 and person 2. The initial unbounded run correctly
refused an empty validation partition; the bounded diagnostic run preserves that
shortage rather than fabricating a split. These are not release partitions.

Five regression tests pass, checking language isolation, third-person syncretism,
unknown-tag handling, government endpoints and spelling evidence isolation.
Automatic checks are not linguistic precision measurements. Agent inspection
covered two examples per realized rule (28 examples), stored with pair IDs; this
was not random sampling, human linguistic validation, or GPU auditing.

[Machine report](../artifacts/lithuanian-extension-20261003/report.json) and
[inspection samples](../artifacts/lithuanian-extension-20261003/inspection-samples.json)
record counts, hashes and provisional status.

# Remaining production work

The 478,930-pair target is aspirational, not supported by this small source.
Connect substantially larger document-backed Lithuanian prose to the prepared
live parser and current v2 additional-only generator. Existing pilot pairs are
new candidates, not a historical v1 release and not accepted audited pairs.
The balanced 1–6-error mixture and additional-only control selection belong to
the shared main campaign; this bounded pilot uses the legacy diagnostic builder.

At the initial pilot stage, observed Lithuanian spelling pairs, broader verb agreement source support,
verb-governed case and carefully licensed subordinate constructions remain gaps.
Do not introduce unconstrained mood or tense substitutions just to increase rule
counts. Audit original correctness, dictionary blind spots and grammatical
precision before release. Preserve upstream attribution/share-alike metadata.

[^ud]: Lithuanian UD morphology and syntax reference.
[^alksnis]: Pinned ALKSNIS source and treebank licensing.
[^lexical]: UniMorph Lithuanian README and data; exact revision is in the generated resource receipt.
[^gec]: Stankevičius and Lukoševičius synthetic Lithuanian GEC implementation.
[^dictionary]: Lithuanian dictionary files and bundled copyright/license.

# Production source connection and attested spelling update

The final production input profile is now
`la_output/resources/lithuanian-extension/production-observed/lt/profile.json`.
It combines the enriched grammar resources and CPU parser with document-backed
Wikipedia plus an exact observed spelling overlay.

`python -m scripts.prepare_lithuanian_sources` pins the HF revision and Parquet
SHA-256 in `config/lithuanian-production-source.json`, then delegates normalization
and stable document ordering to the shared source preparer. Of 211,292 articles,
123,850 complete documents (265,831,481 characters) satisfy the explicit
600–60,000-character document window. There is no document-count cap. Article IDs,
URLs and source revision are retained. This is a source candidate pool, not clean
gold text.[^wikipedia]

A CPU live-parser pilot over 200 documents parsed 4,307 sentences and locally
screened 307 pairs (247 train, 8 validation, 52 test). Grammar contributed only
31 pairs and spelling 276; adjective case, determiner case/gender/number and
preposition case were realized. This **does not meet v2 balance requirements**.
The small uniform Wikipedia sample has no realized finite-person/number edits;
more independent sources, additional lexical support and targeted retrieval will
be needed to support those families. Full-size feasibility is not established by
source availability alone. The 200-document pilot preceded the observed overlay.

ALKSNIS training has no CorrectForm/Typo annotations; HSE training has one Typo
annotation but no CorrectForm, so neither provides usable observed spelling pairs.
A primary university study reports exact spelling corrections in student
coursework.[^observed] Twelve manually transcribed single-word candidates are in
`config/lithuanian-observed-spelling.json`; ten pass the independent dictionary
nonword check and two are rejected because the corrupted spelling is recognized.
Only exact observed forms are used, with no speculative inflection/generalization
or real-word substitution. Counts of these errors were not reported.

`python -m scripts.prepare_lithuanian_observed` creates the overlay without
modifying the historical profiles. Runtime dictionary checks remain mandatory.
Seven regression tests pass. The [production report](../artifacts/lithuanian-extension-20261003/production-report.json)
records source counts, pilot distributions, observed spelling decisions and hashes.
All pairs remain candidates pending model audit; no human linguistic validation
of this DaLA release was performed.

Two further primary resources were investigated but not imported: the General
Lithuanian Corpus reports 8.44 million human-written documents with genre/source
metadata under NewGenLTU OpenRAIL-D, and is a promising source-diversity extension
after selecting suitable contemporary text and reviewing the licence.[^blkt]
The 2026 Lithuanian grammatical-case benchmark contains 305 contrasting pairs,
including exceptions, and is better preserved for independent evaluation than
converted blindly into case substitution rules.[^cases]

[^observed]: Published student-error examples on page 276; agent transcription and dictionary screening, not new native-speaker review.
[^wikipedia]: Immutable HF snapshot with independently checked Parquet SHA-256.
[^blkt]: Corpus publisher's data card; reported size and quality, not independently validated here.
[^cases]: Jakubauskaitė and Alhama 2026; benchmark was not used for training or rule mining.

# Main-gap expansion: v7

The revised pack contains **16 active grammatical rules in 10 families**, **31
exact observed nonword substitutions**, and **six productive spelling mechanisms**.
The prior 24-rule profile remains intact. Compilation and CPU generation continue
to use the shared pipeline; language inputs are in `config/lithuanian-v7.json`,
`config/lithuanian-observed-spelling-v4.json`, and the earlier Lithuanian inputs.

Government now covers a conservative genitive governor list, dative recipients
with a separately required accusative theme, and dictionary-evidenced dative
governors. Every corruption retains the overt nominative subject, finite-verb,
no-adposition, uncoordinated-object and lexical ambiguity guards. Genitive lists
and the recipient examples are supported by the University of Texas Baltic
Online grammar; dative dictionary entries explicitly identify the selected
case. These are contextual grammar constraints, not observed error frequencies.

The extra 21 observed spelling mappings come from the contemporary electronic
letters of respondents R1/R2 (2005–2007 and 2013–2019) in Marija Karkockaitė's
2020 university thesis, appendix 2 page 44. Historical handwritten correspondents
are excluded. All 21 clean forms pass the dictionary and their exact erroneous
forms fail it. This adds evidence breadth without inflecting or otherwise
generalizing an observed substitution. The added productive mechanisms are
diphthong/grapheme confusions, internal consonant duplication and doubled
consonant deletion; every spelling candidate still requires a nonword verdict.

Full pinned Lithuanian UniMorph paradigms now supply descriptive lexical
coverage, rather than restricting paradigms to the tiny ALKSNIS training lemma
list. There are 23,967 generation-eligible and 7,544 unknown-tag veto-only lexical
analyses before adding explicitly evidenced number-unspecified readings. No
lexical form is declared normative merely because UniMorph lists it.

Third-person **number** errors remain disabled. Third-person **person** errors
are licensed with overt third-person pronouns; number-unspecified lexical
readings are added only when identical singular/plural surface forms occur with
all other features equal. The shared opt-in nominal-person guard additionally
permits an overt common-noun nominative subject to supply number when all its
lexical readings agree, preserving that number while changing person to 1/2.
This does not license a third-person number corruption or pro-drop recovery.

## Source ordering and provenance

The full pinned Lithuanian Europarl v8 archive contributes 9,766 chapters grouped
into 403 original sitting-date documents, 88,737,346 paragraph characters. All
chapters from a sitting remain together: no sentence-per-document split trick.
The canonical adapter computes dataset-plus-date document IDs, and the unchanged
`split_for` assigns partitions. Europarl is deliberately first, followed by the
123,850-document Wikipedia source, so parliamentary speech gets a chance before
generic Wikipedia spelling fills the pool. Source ordering does not alter IDs.
The source receipt records this choice and archive checksum. Original European
Parliament source terms still require redistribution review before publication.

Preparation:

```
/tmp/dala-six-venv/bin/python -m scripts.prepare_lithuanian_v4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/dala-six-venv/bin/python -m scripts.diagnose_lithuanian_v4
/tmp/dala-six-venv/bin/python -m pytest -q tests/test_lithuanian_extension.py
```

The preparer defaults to immutable v7 output and refuses an existing destination.
Earlier v4/v5/v6 outputs are preserved. Diagnostics use actual source paragraphs,
CPU Stanza, the current shared source filters and isolated-edit dictionary
screening. Retrieval is targeted; its proportions are not production frequencies.

Primary references added in this step:

- [University of Texas Lithuanian case reference](https://lrc.la.utexas.edu/eieol/litol/50).
- [Karkockaitė 2020 thesis](https://portalcris.vdu.lt/server/api/core/bitstreams/a8731ab1-5437-4fd2-947e-a36eaf6db055/content).
- [padėti dictionary entry](https://en.wiktionary.org/wiki/pad%C4%97ti), [priklausyti](https://en.wiktionary.org/wiki/priklausyti), [vadovauti](https://en.wiktionary.org/wiki/vadovauti).
- [Europarl source project](https://www.statmt.org/europarl/).

No generated pair in this expansion has been GPU-audited or newly validated by
a human Lithuanian linguist. Configured rules, observed corpus support and
linguistic precision remain distinct claims.

## Final CPU evidence and remaining limitations

The final [v7 receipt](../artifacts/lithuanian-extension-v7/final-receipt.json)
pins profile, rulebook, sources and preparation code. The targeted source
diagnostic realizes person agreement in **71 independent sentences / 62 documents
/ 17 verb lemmas**, number agreement in **21 sentences / 19 documents / 9 lemmas**, and
observed spelling in **33 sentences / 33 documents**. All three have support in
train, validation and test. These are diagnostic source counts, not accepted
release counts or production proportions.

Government is newly realized but **remains sparse**: six distinct corpus
sentences from six documents, six object lemmas and four governors
(ieškoti, laukti, priklausyti, vadovauti), spanning genitive and dative. All were
freshly reparsed and screened against final v7. Four are train and two test;
there is no validation example in this bounded diagnostic. The separate
dative-with-accusative-theme rule has no demonstrated corpus yield yet.
Its presence in the rulebook is not counted as demonstrated linguistic coverage.

Twelve Lithuanian regression tests plus five shared syncretic-person tests pass.
Six live parser checks establish positive government/person examples and reject
pro-drop, adposition contexts and third-person number corruption. No safety
restriction was relaxed to fill a coverage quota.
