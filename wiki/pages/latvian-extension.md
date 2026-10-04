---
type: Experiment
title: Latvian extension for additional DaLA v2
description: Versioned Latvian grammar and spelling expansion, parliamentary sources before Wikipedia, and real CPU applicability diagnostics.
status: draft
generated: {by: codex, at: '2026-10-03T06:10:47.988936+00:00'}
sources:
  - id: ud
    resource: https://github.com/UniversalDependencies/UD_Latvian-LVTB/tree/362129ff3becaf341ee73fade58276c3e27455a7
    title: Latvian LVTB UD 2.17 immutable training annotations
  - id: syntax
    resource: https://universaldependencies.org/lv/index.html
    title: Latvian UD annotation conventions
  - id: grammar
    resource: https://dspace.lu.lv/dspace/bitstream/handle/7/54312/A_Kalnaca_I_Lokmane_Latvian_Grammar_2021.pdf
    title: Kalnača and Lokmane, Latvian Grammar (2021)
  - id: dictionary
    resource: https://github.com/wooorm/dictionaries/tree/main/dictionaries/lv
    title: Latvian Hunspell dictionary packaging; actual downloaded revision pinned in resource receipt
  - id: lava
    resource: https://repository.clarin.lv/repository/xmlui/handle/20.500.12574/42
    title: LaVA manually annotated learner corpus
  - id: morphology
    resource: https://github.com/LUMII-AILab/Morphology
    title: Latvian morphological analysis and generation
  - id: unimorph
    resource: https://github.com/unimorph/lav/tree/0103e8ae2f0921378763c7d7875765a3ca3dc8df
    title: Pinned descriptive Latvian UniMorph paradigms
  - id: europarl
    resource: https://opus.nlpl.eu/Europarl.php
    title: OPUS Europarl v8 Latvian parliamentary proceedings
  - id: advice
    resource: https://skrivanek.lv/blogs/
    title: First-party Latvian spelling advice; individual URLs in language recipe
  - id: wikipedia
    resource: https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.lv
    title: Pinned November 2023 Latvian Wikipedia snapshot
---
# Current revision: main gaps addressed before production

The original implementation below is retained as historical evidence. The revised
inputs are prepared by `scripts/prepare_latvian_v2.py` from language-only recipes
under `config/latvian-extension-v2/`. They preserve all original production inputs
and paused outputs. The final profile is:

`la_output/resources/latvian-extension-v2/production/lv/profile.json`

Its source manifest is `sources.json` in the same directory; its rulebook is
`la_output/resources/latvian-extension-v2/lv/rules.json.gz`. The final rulebook
SHA-256 is `5d42f0f5226ccbcdb6fd6dba11aa3afe23a2276633f4e795e3eb246dab971ef5`.
The [final receipt](../artifacts/latvian-extension-v2/manifest.json) also pins the
profile, source manifest, lexical resources, language recipes and shared runtime.

## Grammar and source improvements

The revised pack has **13 grammar rules across ten families**. New verb-governed
case covers six independently evidenced dative governors: `palīdzēt`, `kalpot`,
`kaitēt`, `ticēt`, `sekot`, `līdzināties`. The rule changes dative to nominative
only with a separate overt nominative subject and an indicative finite governor;
preposition-bearing objects, coordination and debitive/experiencer constructions
fail closed. University of Latvia grammar examples support the government
choices (pages 113, 122, 407 and 488).[^grammar]

Pinned UniMorph Latvian paradigms expand only the 233 verb lemmas already present
in the Latvian UD training inventory. Conversion adds 6,500 generation-eligible
analyses and retains 1,634 unknown-tag analyses for ambiguity vetoes. Every
replacement still needs the independent Latvian dictionary. This is descriptive
lexical evidence, not normative or manually validated paradigms.[^unimorph]

First/second-person number and person agreement now have many more applicable
forms. **Third-person number is never corrupted.** An additional person rule can
change a third-person verb into first/second person only when an overt nominative
common-noun subject provides independently unambiguous lexical number. The shared
opt-in context guard requires the replacement to preserve that subject number,
rejects a conflicting lexical source number, and retains syntactic/coordination
and protected-surface checks. This addresses genuine person agreement rather than
pretending number-syncretic Latvian third-person forms differ.

The complete Latvian Europarl v8 archive adds **235,142 paragraphs / 89,144,434
characters grouped into 403 sitting dates**. All chapters from one sitting stay in
one document. The production manifest places **Europarl before Wikipedia** to
supply overt first/second-person clauses before exhausting the candidate pool on
encyclopedic prose. Existing Wikipedia article identities remain unchanged;
76,621 Wikipedia documents remain available afterward. Raw text is preserved and
sentence screening remains mandatory. Parliamentary translations are suitable
candidate prose, not grammaticality gold.[^europarl]

## Spelling improvements

Screened lexical mappings increase **38 → 66**: 43 explicit UD training
corrections and 23 authored spelling examples from first-party language advice.
The extra UD examples include lowercased sentence-initial common words and
explicit nonword corrections of function words. Names, arbitrary casing changes,
spacing changes and foreign words stay excluded. Dictionary-accepted targets,
ambiguous corrections and distant substitutions are still vetoed.

The authored inventory includes, for example, `abonements → abonoments`,
`oriģināls → orģināls`, and `dilemma → dilema`; these examples are not learner
frequency estimates. Every entry records its own source URL and the downloaded
advisory pages are checksum-pinned. The reviewed `bruņurupucis / bruņrupucis`
comparison was deliberately excluded because the source accepts both forms.
No inflected spelling mappings were invented from headword examples.[^advice]

Productive spelling generators increase **3 → 6**: internal deletion,
transposition, diacritic removal, macron insertion, doubled-consonant deletion and
bounded consonant duplication. They reuse existing shared operations and apply
independent nonword checks; they are synthetic mechanisms, not additional observed
mistakes. In the uniform real-parser diagnostic, 13 distinct lexical spelling
mappings and all six generators were applicable.

## Real-parser evidence

The CPU diagnostics preserve complete paragraphs and sitting identities, use the
actual Latvian Stanza parser and the production pack's source screening and
candidate generator, and count **distinct originals**, not inflated edit variants.
A uniform hash sample of 800 paragraphs covers 192 sittings. A separate targeted
retrieval diagnostic uses 1,158 complete paragraphs from 202 sittings. Targeted
retrieval is based on source text and forms, not held-out performance; these are
engineering diagnostics, not an independent benchmark.

| Family / rule | Uniform originals / documents / edited lemmas | Targeted originals / documents / edited lemmas |
|---|---:|---:|
| Verb number, overt first/second-person subject | 134 / 90 / 29 | 277 / 133 / 38 |
| Verb person, all rules combined | 204 / 114 / 38 | 387 / 150 / 54 |
| New nominal-subject person rule alone | 90 / 67 / 21 | 141 / 96 / 37 |
| New verb-governed case | 0 / 0 / 0 | 18 / 15 / 11 |
| Preposition case | 60 / 47 / 46 | 100 / 77 / 68 |
| Adjective gender | 34 / 30 / 18 | 66 / 55 / 25 |
| Adjective number | 57 / 48 / 18 | 101 / 80 / 22 |
| Adjective case | 168 / 100 / 47 | 307 / 136 / 57 |
| Determiner gender | 5 / 5 / 3 | 6 / 6 / 3 |
| Determiner number | 186 / 97 / 15 | 355 / 145 / 16 |
| Determiner case | 328 / 135 / 26 | 602 / 168 / 29 |

Government realizes five governors in the targeted sample. The uniform zero is
retained honestly: government and determiner gender remain thin and need production
coverage tracking/top-ups. They no longer lack an implemented or demonstrated
rule. Verb agreement is now demonstrated across dozens of edited lemmas and many
independent sittings in the uniform sample, unlike the original Wikipedia pilot.

Artifacts: [uniform support](../artifacts/latvian-extension-v2/final-uniform/support.json),
[targeted support](../artifacts/latvian-extension-v2/final-targeted/support.json), and
[inspection record](../artifacts/latvian-extension-v2/inspection-receipt.json).
Counts are applicability, **not accepted/audited pairs or selected production
fractions**. Lemma counts are parser-derived; government also records governing
lemmas separately. Original texts and all errors/compositions still require the
later GPU audit. LaVA bulk access remains gated/unverified; no learner evaluation
corpus was used as clean source material or mined for these rules.

Twelve relevant tests pass: seven Latvian input/guard regressions and five shared
syncretic-person regressions. Sample inspection was by an agent; there has been
no native/human linguistic validation, GPU audit or upload in this extension.
`git diff --check` passes. Reproduction, with checksum verification/downloads:

```sh
/tmp/dala-six-venv/bin/python -m scripts.prepare_latvian_v2 --sources
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/dala-six-venv/bin/python -m scripts.diagnose_latvian_v2 --kind uniform --workers 8 --output /tmp/lv-uniform-review
```

# Implementation

The user explicitly requested a separate Latvian background agent while the main
additional-v2 campaign continues. `scripts/prepare_latvian_extension.py` prepares
Latvian inputs only. Corruption generation uses the existing shared compiler,
`MorphologyPack`, source adapters, Stanza parser and `dala.pipeline.build`.
No grammar rules or observed mistake mappings are borrowed from another language.

`config/european/lv.json` supplies 11 grammar rules across nine families:
adjective and determiner gender, number and case; finite verb person and number;
and preposition case with separate genitive, accusative and dative controllers.
The immutable LVTB **training** file supplies attested forms; official development
and test annotations are neither downloaded nor mined. Compiler safeguards retain
all unchanged features, require repeated attestations, and veto known syncretism.
The 11 active rules contain 3,958 directed form mappings, not 3,958 independently
validated error patterns.[^ud][^syntax]

Latvian requires explicit restrictions. Third-person verbs do not provide a safe
number contrast: verb rules require overt first/second-person pronouns and
indicative forms. Preposition rules require singular noun complements, exclude
variable `uz`, preserve number, and substitute only nominative/locative forms.
Plural government and broader contextual case changes are not inferred from
singular patterns. Grammar evidence includes section 2.7.1 of the University of
Latvia grammar.[^grammar]

# Spelling evidence

The extension extracts explicit `CorrectForm` annotations marked only
`CorrectionType=Spelling`, excludes foreign words, names, multiword/spacing
corrections, and retains lowercase content words. Shared screening rejects
accepted-word targets, unrecognized originals, nonlocal edits and ambiguous
corrections. **38 observed nonword mappings survive**. These are observed LVTB
training corrections, not LaVA learner data and not common-error frequency
estimates. Three productive generators additionally cover internal deletion,
internal transposition and Latvian diacritic removal; every emitted replacement
must fail the independent Latvian dictionary.[^ud][^dictionary]

LaVA is promising manually annotated learner evidence, but bulk annotation access
and corpus-specific reuse were not verified in this implementation. No patterns
are fabricated from its description. LUMII morphology is a promising next source
of fuller paradigms; this implementation has not integrated it.[^lava][^morphology]

# Source and executable profiles

* `config/languages/lv.json`: basic annotated LVTB pilot.
* `la_output/resources/latvian-extension/lv/profile.json`: annotated pilot plus
  observed spelling and explicit grammar provenance.
* `la_output/resources/latvian-extension/production/lv/profile.json`: the same
  rulebook with full prepared Wikipedia candidate source and checksum-pinned
  Latvian Stanza models. Shared parser code specifies `use_gpu=False`.
* `la_output/resources/latvian-extension/production/lv/sources.json`: canonical
  JSONL manifest retaining Wikipedia article identity, revision, language and URL.

Wikipedia contains 123,413 downloaded articles. The conservative complete-document
length window of 600–60,000 characters retains **76,621 documents / 179,380,600
characters**. The full immutable parquet remains available; this is a candidate
source, not clean gold. License metadata, full-file checksum and parser model
hashes are recorded with the generated resources.[^wikipedia]

Reproduce inputs with:

```sh
/tmp/dala-six-venv/bin/python -m scripts.prepare_latvian_extension --prepare-base --production-sources
```

# CPU pilot evidence

| Measure | Annotated LVTB pilot | Live Wikipedia pilot |
|---|---:|---:|
| Documents processed | 1,165 | 100 |
| Sentences processed | 2,570 | 2,115 |
| Candidate pairs | 1,231 | 515 |
| Train / validation / test | 983 / 121 / 127 | 420 / 33 / 62 |
| Grammar / spelling pairs | 575 / 656 | 195 / 320 |
| Realized grammar families | 8 | 7 |

Outputs are respectively `la_output/european_pilots/lv_observed_20261003/lv`
and `la_output/european_pilots/lv_wikipedia_20261003/lv`. Both runs completed
successfully with exact reconstruction, correction roundtrip, text uniqueness and
document split isolation checks. These are single-error diagnostics, **not** a
balanced additional-v2 release. Their legacy pilot controls are not intended for
combined training; the main v2 selector/exporter must enforce clean uniqueness and
v1 pair exclusion. No Latvian v1 release is implied.

There are important measured limits: only one observed mapping was selected in
the bounded UD pilot. Determiner gender had zero UD applicability, but three
applicable sentences and one selected pair in the Wikipedia pilot. Neither verb
agreement family appeared in the encyclopedic sample, where overt first/second-
person clauses are uncommon. They did appear in the UD pilot (10 number and nine
person pairs). Broader clean source genres or targeted retrieval are needed before
claiming representative production agreement coverage.

# Validation and remaining work

Three Latvian-specific automated regression tests pass, covering exclusion of
plural/variable preposition government, exclusion of third-person and nonindicative
verb number changes, and strict extraction of explicit spelling evidence. Agent
inspection covered two sampled examples per realized grammar family and all 38
lexical mappings. Sampled Wikipedia originals include a missing-comma risk;
lexical screening is not a grammaticality oracle. **No native/human linguistic
review or GPU audit was performed.**

[Receipts and samples](../artifacts/latvian-extension-20261003/support.json) separate
configured mappings, realized candidates and actual verification. Production must
use the main additional-v2 candidate/composition machinery, screen originals,
audit errors and compositions, and select balanced splits. The target remains
478,930 accepted new pairs, subject to actual source/quality/coverage capacity;
these pilots do not prove that capacity. Remaining input work is expanded
independent paradigms, more observed spellings, and source coverage for rare
agreement families. Corpus-wide generation is not started by this extension
worker; the production profile is ready for the main campaign.

[^ud]: Pinned training-only LVTB resource; CC BY-SA 4.0. Evidence includes mistakes, so annotated-error sentences are excluded as clean originals.
[^syntax]: Language-specific agreement, UD feature and dependency conventions.
[^grammar]: University of Latvia grammar: singular/plural government and genuine person/number contrasts.
[^dictionary]: Actual dictionary revision and file hashes appear in `la_output/resources/european/lv/receipt.json`.
[^lava]: Metadata describes manually checked morphology and manually annotated learner errors; no bulk export was verified here.
[^morphology]: Upstream analyzer/generator investigated as a future lexical expansion resource.
[^wikipedia]: Immutable snapshot; downloaded parquet SHA-256 is `a36e9c565a71fbc25d129c8a3c8026da40e383ec0e36e584e84fd86a11d0b35d`.

[^unimorph]: Immutable UniMorph revision; raw SHA-256 `87e2fa40a690c1f6ea4f020065a4c30518eccc6e270daf91df33a730d6ae9e41`. Only training-attested verb lemmas are expanded. Unknown analyses remain veto-only.
[^europarl]: OPUS archive license delegates to original European Parliament source terms. Complete sitting dates are the split unit; raw archive is preserved and checksum-pinned.
[^advice]: `config/latvian-extension-v2/spelling-advice.json` holds 23 individually sourced mappings, including the Latvian Language Agency's [abonements advice](https://www.valodaskonsultacijas.lv/en/questions/976). `resources.json` pins downloaded source pages. All entries were independently dictionary-screened; no broad learner-frequency claim is made.
