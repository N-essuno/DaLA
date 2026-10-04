---
type: Experiment
title: Fourth-wave DaLA v2 language extension
description: Eleven language-owned rule inputs, CPU coverage admission, resource risks and ongoing expansion.
status: draft
generated: {by: codex, at: '2026-10-03T12:00:00+00:00'}
sources:
  - id: wave
    resource: /work/mimir/HRM-Text/wiki/pages/fourth-language-extension-wave.md
    title: HRM-Text fourth language extension wave
  - id: ud
    resource: https://universaldependencies.org/
    title: Native UD morphology and syntax documentation
  - id: dictionary
    resource: https://github.com/wooorm/dictionaries
    title: Independently packaged language-specific spelling dictionaries
  - id: persian
    resource: https://github.com/rominaoji/PerSpellData
    title: Persian spelling evidence lead; synthetic corpus is not observed natural errors
  - id: bg-a2
    resource: https://refugee-integration.bg/wp-content/uploads/2023/04/A2-English.pdf
    title: Native-authored Bulgarian A2 reference
  - id: bg-article
    resource: https://ibl.bas.bg/pishi_pravilno/otnovo-za-palniya-i-kratkiya-tchlen/
    title: Bulgarian Academy of Sciences full and short article guidance
  - id: sk-morph
    resource: https://korpus.sk/en/corpora-and-databases/databases/morphology-database/
    title: Slovak National Corpus morphology database
  - id: hr-confusion
    resource: https://ispravi.me/confusion/index.en.html
    title: Observed Croatian correction examples
  - id: sq-pos
    resource: https://arxiv.org/abs/1912.00991
    title: Albanian morphological tagging resource
  - id: bg-spelling
    resource: https://bg.wiktionary.org/wiki/Уикиречник:Български/Правописни_грешки
    title: Published Bulgarian spelling examples, revision 1118233
  - id: sr-script
    resource: https://www.unicode.org/wg2/docs/n5124R-CD6th-3-DOC.pdf
    title: Unicode Serbian Latin and Cyrillic correspondences
  - id: lb-lod
    resource: https://data.public.lu/fr/datasets/letzebuerger-online-dictionnaire-raw-data/
    title: Official Luxembourgish dictionary data under CC0
  - id: sr-spelling
    resource: https://www.pismenica.rs/najcesce-pravopisne-greske/?lang=lat
    title: Serbian editorial spelling guidance
  - id: fa-dom
    resource: https://sites.la.utexas.edu/persian_online_resources/language-specific-grammar/direct-object-marker-2/
    title: University of Texas Persian direct object marking
  - id: fa-subj
    resource: https://sites.la.utexas.edu/persian_online_resources/verbs/subjunctive-1/
    title: University of Texas Persian subjunctive
  - id: fa-count
    resource: https://sites.la.utexas.edu/persian_online_resources/numbers-1/counting-words/
    title: University of Texas Persian counting constructions
---
# Scope and completion contract

The owner requests Albanian (sq), Belarusian (be), Bosnian (bs), Bulgarian (bg),
Croatian (hr), Hungarian (hu), Luxembourgish (lb), Serbian (sr), Slovak (sk),
Slovenian (sl), and Persian (fa), in addition to the existing 23 v2 languages.
These eleven have no v1 release. Do not fabricate historical overlap restrictions.
The continuing objective is CPU generation ready for GPU audit for all languages,
with dynamic scheduling, at most 320 clients and 64 logical CPUs reserved.
The older production-tail six-hour waivers **do not waive new-language admission**.

# Shared implementation and current evidence

`config/wave4/<language>.json` owns grammar definitions, subject/controller words,
spelling alphabets/confusions, resource selections, prompts and known gaps.
`prepare_wave4` calls the existing compiler and resource preparation; the same
MorphologyPack, source checks, edit composer and lexical checker are reused.
No rules, mappings or dictionaries are borrowed across language boundaries.
Bosnian/Croatian/Serbian remain distinct; Serbian scripts need separate evidence.

`probe_wave4_coverage` measures actual native training-sentence applicability
using the existing annotated or live parser and dictionary screening, recording
unique source sentences/forms and representative pairs for every family. A
configured rule or a large mapping count is not proof of usable coverage.
`wave4_gate.evaluate` fails closed on missing/stale/cross-language evidence,
insufficient family or lexical breadth, missing negative/valid-alternative tests,
and language-specific script/ambiguity cases. The policy currently requires
25 distinct sentences and 5 source forms per supported family, 5 supported spelling
families, 30 sourced lexical spelling mappings, and 12 negative probes; grammar
requirements are typology-specific. The checker compares all 23 existing language
inventories and preserves actual unsupported families in its report.

**No fourth-wave language is admitted to production yet.** Initial positive probes
expose thin Albanian morphology, Hungarian and Persian grammar gaps, and shortages
in multiple finite-agreement families. Observed spelling inventories still need
sourced expansion. Gate evidence cannot be manufactured or inferred from a label.
CPU eligibility is not independent grammaticality verification or human review.

# Resource and correctness issues found

- Nine languages have native UD training resources and Stanza models. Bosnian
  has no verified native UD training/model setup in the current stack.
- Luxembourgish LuxBank r2.17 has no training split and Stanza has no matching
  model. Its official test text is not mined. Investigate native lexica and
  supported parsers; do not substitute German rules.
- Albanian and Belarusian dictionaries are pinned separately from LibreOffice
  and 375gnu/hunspell-be. A native Bosnian dictionary is pinned from ebukva/bs_BA.
- Serbian's initial packaged dictionary was Cyrillic while SET text was Latin.
  A separate versioned Latin dictionary resource corrects that mismatch. The
  original resources remain intact; Cyrillic still needs separate validation.
- The shared source filter required uppercase initials and rejected Persian.
  Added a data-driven, explicitly opted-in caseless initial-letter pattern;
  default behavior for existing languages is unchanged. Combining marks and
  foreign initials still fail. ZWNJ and script variants must be preserved.
- First probes ran concurrently with a preparer rewriting resource receipts;
  Belarusian correctly failed its checksum guard. Rerun after preparation ends;
  never disable the checksum. Subsequent resource versions should be immutable.

21 automatic gate/source-syntax/additional-pipeline tests passed. These are
mechanical regression checks, not native linguistic validation.

# Runtime and evidence

Pinned resources and probe reports: `la_output/resources/wave4/` and versioned
language directories under `la_output/resources/european/`.
Research discovery includes immutable UD tree references, dictionary revisions,
Stanza package availability, and UniMorph availability. New canonical Wikimedia
files already downloaded by HRM-Text remain candidate sources, not clean gold.
No instruction data, benchmark holdouts or unrelated NC sources are admitted.

Czech completed its old CPU campaign. Its 12 released slots are reserved for
fourth-wave preparation/probes; previous active generation has 308 assigned
clients. Four initial annotation probes plus two resource/model workers fit this
reservation; parser threads are one and CUDA is disabled. CPU probes inherit the
same 320-CPU affinity. Rebalance again as old generation finishes and new languages
pass admission; do not oversubscribe clients across separate launchers.

# Lexical expansion and rolling monitoring (2026-10-03)

The shared UniMorph converter and expansion assembler now accept explicit input,
profile and output roots. Fourth-wave lexica therefore use the same compiler as
older languages and immutable `wave4/lexical-v2` / `lexical-v3` candidate bundles.
Native descriptive paradigms are limited to native training lemmas. Unknown
register, clitic and language-specific tags remain veto-only. Dictionary screening
is still mandatory; descriptive forms are never promoted into the normative lexicon.

Belarusian acute stress notation and Slovenian acute/grave/circumflex notation
are removed only by explicit source recipes, with source guidelines recorded.
Caron, breve and other lexical letter distinctions remain intact. The Belarusian
conversion consequently grows from 686 to 10,804 eligible lexical analyses;
that is an input increase, not a claim of realized family coverage.

Persian Seraji frequently omits Mood/VerbForm on indicative finite forms.
An opt-in annotation default requires a verbal POS, explicit person, number and
present/past tense, and absent Mood and VerbForm. Explicit participles,
infinitives and moods are untouched. The same defaults apply to training
morphology and runtime source screening. Runtime handling also covers ZWNJ
verbal tokens without making those tokens eligible for unsafe character edits.
Bulgarian/Belarusian number rules now explicitly account for gender being absent
in plural morphology; other features and syncretism vetoes remain enforced.

30 automatic tests passed (lexical conversion, annotation defaults, admission,
source syntax and additional-only generation). Annotated and live probes remain
required for every new frozen bundle. None of these checks is human validation.

`scripts/watch_additional_campaign.py` writes immutable minute snapshots.
`scripts/report_campaign_window.py` estimates each deficient quota/family cell
from the nearest rolling 15-minute observation, reports the actual window, and
flags coverage cells exceeding six hours or showing no progress. Resets and
changed output paths cannot masquerade as throughput. CPU accounting from these
snapshots excludes processes born/exited within the interval and can undercount
restarts; stable post-restart measurements are required for worker decisions.

English and Icelandic have released their worker pools into CPU export. Workers
were reassigned to Dutch, Danish and Ukrainian; 308 old-campaign clients plus
12 preparation slots remain within the 320 ceiling. Rebalance receipts are under
`la_output/v2/wave4-rebalance*-20261003/`. No admitted fourth-wave generation yet.

Pinned spelling leads are under `wave4/spelling/`: Spellux's Luxembourgish
correction dictionary and PerSpellData's Persian confusion resources. Spellux
explicitly documents false corrections; its raw mappings must not be admitted
wholesale. Persian normalization/spacing and colloquial-to-formal substitutions
must not be confused with spelling errors. Both remain evidence candidates.

# Native contexts and spelling review

Hungarian now has shared, data-configured contexts for definite-object conjugation
and explicit nominal possessor agreement, with controller/coordination checks and
protected tokens for multi-error composition. Direct-object accusative government
uses Hungarian controller lemmas. The native annotated probe finds 37 sentences
for possessor agreement (34 forms), 11 for object definiteness (10 forms), and
84 for verb person (82 forms). Sparse case and number coverage still block admission.
The explicit common-noun subject context raises Slovenian verb-person support to
238 annotated sentences (29 forms) and Persian to 131 (36 forms); number remains
separate and Persian nominal-number corruption is intentionally not enabled.

Spelling review inputs `config/wave4/spelling/sl.json` and `fa.json` contain 53
and 60 exact dictionary-screened mappings, respectively. Slovenian uses only
manually reviewed authentic-origin spelling examples from DASSLE (Šolar and
language-consultation origins), excluding GPT examples and vocabulary/style.
Its CC-BY-NC-SA-4.0 restriction is retained. Persian uses expert-curated
LanguageTool examples; these are **not** called naturally observed frequencies.
Names, orthographic variants, glyph normalization, register, spacing and
ambiguous real-word replacements are excluded. Review is agent inspection,
not native linguistic validation. The admission gate now rejects synthetic or
untraceable mappings from its sourced lexical inventory count.

Nine deterministic Wikipedia diagnostic pools contain 2,000 full documents each,
with source IDs retained, per-shard SHA-256 pins and existing parser profiles.
The shared source-preparation code supports multi-shard Wikipedia receipts;
no translated sentences or cross-language rules are used. Live probes now also
use the shared canonical source adapter and have started 10,000-sentence probes.
These are diagnostics, not production or audit acceptance. Resource folders:
`wave4/wikipedia-pins/`, `wave4/wikipedia-pilot-v1/`, `wave4/lexical-v5/`.

75 focused automatic regression checks passed before the latest demonstrative
expansion. Danish subsequently filled its quotas and released its pool. Current
old-generation allocation is Dutch 264, Ukrainian 44, plus 12 preparation slots.
Rebalance receipts preserve exact output/identity and restart commands; exporters
are allowed to finish independently. A 30-second stable post-rebalance sample
before the last reallocation measured Dutch 210/224 and Ukrainian 29/32 used/
assigned core equivalents. Restart windows are not valid measurements of current
CPU efficiency.

# CPU continuation and new native inputs (2026-10-03)

The continuing goal covers 34 languages (23 existing plus the eleven fourth-wave
languages), with 320 client slots and 64 logical CPUs reserved for other work.
Dutch and Ukrainian are the remaining old-campaign generators; Danish, English
and Icelandic have finished CPU export. At the 15-minute observation ending
1791032336, Dutch used 244.1 core equivalents of 264 workers and Ukrainian 35.3
of 44. Ukrainian's remaining government cell had 235 examples missing, projecting
0.92 hours. Dutch's slowest volume cells projected 8.7–9.8 hours; these are volume
quotas, not stalled coverage cells eligible for the six-hour coverage resolution.
These observations are time-specific, not continuing promises of throughput.

A restart exposed an old runtime isolation flaw: its config directory linked to
root, so new fourth-wave policy families changed the legacy checkpoint identity.
The affected Dutch/Ukrainian clients correctly refused to resume. The exact
checkpoint policy was recovered into each runtime, with code hashes verified;
no migration guard was bypassed and no retained pairs were deleted. Receipts are
in `la_output/v2/wave4-policy-isolation-20261003/`. Restart/rollout tooling now
isolates policy configuration and preserves priority-document arguments.

First-release v2 preparation now explicitly creates an empty prior-pair/control
index only when `prior_release_policy=none_first_release_v2` and no published v1
files exist. Tests reject using this route to bypass a real v1 dataset. Within-v2
pair and clean-control deduplication remains unchanged.

Reviewed spelling inputs now also contain Hungarian 52 HunLearner noun mappings
and Slovak 49 CHIBY spelling mappings. They are dictionary-screened agent selections,
not native human validation. HunLearner's redistribution license remains unresolved;
its use is restricted to CPU research pending release review. Slovak CHIBY retains
CC-BY-SA-4.0 source attribution. Neither inventory is padded with arbitrary typos.

Persian lexical integration now explicitly projects whitelisted compound light
verbs to their native Seraji stem lemmas, permits interior ZWNJ only by language
configuration, deduplicates projected analyses with source forms preserved, and
assigns indicative mood only outside explicit subjunctive/imperative/nonfinite
categories. Unknown colloquial tags remain veto-only. The resulting `lexical-v8/fa`
has 3,871 compiled candidate mappings versus 268 before these alignments. This is
not evidence that Persian's missing grammar families have been covered.

The shared assembler supports explicit `--attested-only` compilation for languages
without a verified supplementary lexicon. It does not fabricate UniMorph provenance
or silently accept missing files. Croatian, Serbian and Slovak `attested-v2` inputs
use this route. Updated annotated/live probes are under `wave4/wikipedia-pilot-v2`;
production remains gated. Bulgarian additionally has a guarded subject-relative
agreement context, with explicit nominal antecedent and ambiguity/coordination
checks. Its licensing evidence is the native-authored Bulgarian A2 reference.[^bg-a2]

A native Slovak morphological database has been downloaded and pinned for diagnosis.
It supplies full paradigms, but its source page combines a research-only statement
with several licenses; release interpretation remains to be resolved.[^sk-morph]

[^bg-a2]: Andonova, Sabeva and Zagorova, *Bulgarian for Refugees, A2 reference materials*, Caritas Sofia, 2014. https://refugee-integration.bg/wp-content/uploads/2023/04/A2-English.pdf
[^sk-morph]: Slovak National Corpus, Morphology database, version 2015-02-05. https://korpus.sk/en/corpora-and-databases/databases/morphology-database/

The native Slovak tagged lexicon now passes through a shared declarative converter,
`scripts.prepare_tagged_lexicon.py`, with all tag positions in
`config/wave4/tagged-lexicons/sk.json`. It adds 268,600 generation-eligible analyses
and retains 39,969 unrecognized-tag analyses as ambiguity vetoes. Conversion was
compared against 39,473 native UD training tokens: a handful of inconsistent
polarity/finite-versus-participle annotations remain documented, not silently
rewritten. The `lexical-v11/sk` bundle compiles 307,595 candidate mappings; actual
live support and source screening still determine usability.

Bulgarian full/short article corruption uses a separate shared contextual operator:
only a definite masculine singular common-noun subject with a finite agreeing verb,
no nominal modifiers/coordination, and a same-lemma dictionary-recognized source/
replacement pair. Its 241 mappings derive from descriptive native paradigms, not
suffix guessing. Proper names and object positions are tested exclusions. Native
standard-language guidance documents this distinction and its name exceptions.[^bg-article]

Croatian's unavailable bulk spelling download did not end the investigation.
The native service exposes observed examples through its public confusion-matrix
interface; six JSON matrices are pinned under `wave4/spelling/ispravime`.
Dictionary screening produced 9,783 candidates, of which 58 common errors were
agent-selected, excluding valid standard/dialect alternatives and names.[^hr-confusion]
Luxembourgish independently gained 46 agent-selected LibreOffice autocorrections;
these are curated examples, not measured natural frequencies. Equivalent Croatian/
Serbian LibreOffice files contained no useful single-word mappings and were not
counted as coverage.

An Albanian native morphology training file was pinned from Albanian-POS (CC-BY-4.0),
excluding its development/test and synthetic-short-sentence files. It has missing
adjective agreement features, a `Degre` annotation convention and some inconsistent
features; it is not admitted as a plug-in replacement for the STAF dependency
resource. Reconciliation is required before generation.[^sq-pos]

77 focused automatic tests passed before the latest article-context addition;
its subsequent linguistic regression file passed all 47 tests. This remains
software validation and agent inspection, not independent native judgment.

[^bg-article]: Bulgarian Academy of Sciences, “Отново за пълния и краткия член”. https://ibl.bas.bg/pishi_pravilno/otnovo-za-palniya-i-kratkiya-tchlen/
[^hr-confusion]: Ispravi.me, observed Croatian correction confusion matrices. https://ispravi.me/confusion/index.en.html
[^sq-pos]: Kote et al., *Morphological Tagging and Lemmatization of Albanian*, 2019; training resource at https://github.com/NeldaKote/Albanian-POS . https://arxiv.org/abs/1912.00991


## Coverage measurements and source-annotation repairs

The 30,000-sentence diagnostic probes measured all nine configured grammar
families in Slovenian and Croatian above the 25-sentence/five-form floor.
Slovenian also passed five spelling-family floors; Croatian's doubled-consonant
family had only 13 sentences/seven forms and needs the larger probe or additional
observed mechanisms. Hungarian covered six grammar families, but governed case
had nine sentences/nine forms before the expanded controller list. These are
measured applicability results, not admission or precision certification.

Agent inspection of one example per grammar family in Slovenian and Croatian
caught Croatian `je → nisam`: native training annotations sometimes omit negative
polarity. The shared compiler now supports language-owned, closed auxiliary
subparadigm constraints. Croatian and Serbian inputs separately preserve negative,
clitic, stressed and perfective auxiliary series, with native resource references.
No cross-language rule fallback is introduced. `lexical-v14/hr` and `/sr` contain
the repaired mappings. `lexical-v13/hr` is an incomplete failed preparation and
must not be used. Profile validation now happens before creating output files.

83 focused automatic tests passed after this repair. Ten focused tests then
passed for closed-inventory coverage, form constraints and script conversion.
This is software evidence; no native human linguistic validation has occurred.

Six candidate languages are being re-probed against copied code/configuration
in `wave4/admission-v1/runtime`. Resources retain pinned identities. The shared
`scripts.freeze_wave4_probes.py` prevents ongoing root edits from changing the
meaning of a running probe. Per-rule counts distinguish observed mappings from
character generators that share a family; minute progress files expose stalls.
Later root changes do not retroactively apply to this snapshot.

Bulgarian gained 65 dictionary-screened, agent-selected published spelling
examples, distinct from observed correction frequencies.[^bg-spelling] Its
receipt hashes the saved web-tool retrieval, not unavailable raw upstream HTML.
Persian now has a guarded nonhuman singular-subject number rule; human/honorific
and licensed inanimate-plural agreement remain excluded. These additions still
require live coverage and negative-context checks.

A closed-paradigm admission option requires every explicitly sourced form plus
all 25 distinct-sentence support; it does not lower the sentence threshold.
Bulgarian subject relatives have four forms (който/която/което/които), so inventing
a fifth form to satisfy a lexical-diversity threshold would be inappropriate.
The updated policy requires all four. Existing probe snapshots without form
lists cannot satisfy this new evidence route.

Serbian's Latin native parser/dictionary rejected most Cyrillic Wikipedia input.
A language-owned Cyrillic-to-Latin rendering now uses the shared source transform,
retaining document IDs, original text hashes, mapping identity and original
snapshots.[^sr-script] It preserves digraph case and leaves mixed/foreign-alphabet
words untouched. It performs no lexical or standard-language substitution.
The Latin source pilot is separate and is not yet production-admitted.

Revision-based spelling mining encountered HTTP 429. The miner now stops and
records a paused result on rate limiting instead of trying the remaining
comparisons; successful requests are paced. Those unfinished candidates count
as no coverage. Belarusian, Albanian, Bosnian and Serbian still need adequate
reviewed spelling inventories; Bosnian/Luxembourgish also need native grammar
resource/parser resolution before production.

[^bg-spelling]: Bulgarian Wiktionary common spelling examples; selected subset
excludes valid variants, names and semantic changes. Source revision 1118233.
[^sr-script]: Unicode script correspondence evidence; the transform is explicitly
Serbian input data, not a general Cyrillic transliterator.


The Serbian spelling inventory now contains 49 independently sourced and
native-dictionary-screened single-word errors selected from Pismenica's Serbian
editorial guidance (seven alphabetic pages). These are published curated examples,
not measured natural error frequencies. Source snapshots and selection evidence
are in `wave4/spelling/pismenica` and `wave4/mined-evidence/sr`; candidate bundle
`lexical-v15/sr` includes them. The currently running Serbian script probe uses
v14 and therefore does not measure these new mappings. Its first 9,962 parsed
sentences yielded 1,551 eligible sentences, versus 299 eligible across 30,000 in
the unconverted source probe; counts are diagnostic, not precision estimates.

Persian `lexical-v16/fa` adds a bounded direct-object-marker omission: only an
explicit personal-pronoun object followed by را, with a separate overt subject
and finite verb. Indirect objects, common-noun objects, coordination and modifiers
are excluded. Source: University of Texas Persian grammar, Direct Object Marker 2.
The focused linguistic/source/gate suite passed 59 tests. Live yield remains
unmeasured for this addition.

Ukrainian generation subsequently finished its last coverage cell and entered
CPU audit-pool export. Parser children exited. Its 44 workers were reassigned to
Dutch, increasing Dutch from 264 to 308, with the 12-worker preparation allowance
unchanged. Restart receipts: `la_output/v2/wave4-rebalance4-20261003/`.
No Ukrainian pairs were discarded and export was left running.

Automatic counterfactual safety probes are queued after coverage completion for
seven candidate languages. They use real native parsed examples but deliberately
mutate POS/dependencies/lexical ambiguity to exercise rejection guards. Their
reports keep agent inspection false until separately recorded; they cannot
establish native grammatical precision or substitute for the later GPU audit.


## Later guard tests and native-resource expansion

Slovak's automated lexical-alternative probe found a shared nominal-agreement
loophole: a syncretic replacement could be emitted through an alternative compiled
case pair even when another reading was licensed by a possible head analysis.
The guard now unions all compatible replacement readings before testing the head.
Known incompatible non-target features are excluded, while underspecified readings
remain conservative vetoes. A Slovak regression reproduces the bypass. This fix
requires refreshed coverage/safety evidence; earlier frozen reports are diagnostic
and cannot admit the corrected runtime. Existing old-language output is retained
as unaudited candidates; this is also a reason for the planned grammatical audit,
not a claim that previous candidates are independently verified.

The shared probe supports deterministic input sharding and exact union of source
sentence hashes and original forms. The merger rejects incomplete, duplicate,
stale-identity and inconsistent-count shards. This permits parallel coverage
measurement without inflating breadth through duplicate sentences. 66 focused
automatic tests passed across linguistic guards, source transforms, XML conversion,
closed-form admission and shard merging.

Persian `lexical-v19/fa` now has five configured grammar families: verb person,
verb number, object marking, matrix-licensed subordinate mood and counted-noun
number. Desire/necessity clauses require an explicit matrix licensor plus که;
generic complementizers alone do not license a mood corruption.[^fa-subj]
Counted nouns require a directly adjacent plain cardinal and a native-attested
plural replacement, with complex quantified/possessive/coordinated expressions
excluded.[^fa-count] The formerly proposed possessive-clitic family is removed
from mandatory admission because arbitrary possessive changes can leave a sentence
correct. The five-family minimum remains. Configuration still is not evidence of
live yield. The nominal-subject whitelist was expanded to 83 nonhuman concrete/
abstract lemmas; human titles, collective organizations and quantity heads stay
excluded. Expanded Persian/Serbian pools now contain 10,000 full documents each.

Official LOD data were downloaded with receipt under `wave4/lod`.[^lb-lod]
A shared declarative XML converter, `scripts.prepare_xml_lexicon.py`, and a native
Luxembourgish recipe extracted 38,819 analyses across 6,133 lemma/POS combinations
from 26,827 entries. It uses explicit category labels, excludes unlabelled and
numeric adjective categories, and never splits multiword/separable verb forms
into guessed single-word paradigms. Original complete XML and SHA receipts are
retained. These resources improve the native morphology basis but are not yet
integrated with a validated Luxembourgish parser.

Source-script conversion was moved after deterministic pilot selection when no
targeted retrieval is requested. This avoids transliterating hundreds of thousands
of unused Serbian documents. Retrieval that needs transformed text still transforms
before matching. Original document IDs and per-selected-document provenance remain.

[^lb-lod]: Dataset API explicitly reports `cc-zero`; archive 2019-11-14, 977,104,640 bytes.
[^sr-spelling]: Pismenica native-language editorial tables; selected spelling facts only.
[^fa-dom]: Explicit personal objects require the marker; unspecified common-noun
objects are deliberately not covered by this operator.
[^fa-subj]: Native Persian grammar guidance; selected desire/necessity contexts only.
[^fa-count]: Counting construction uses a singular noun following the cardinal.


## Frozen parallel admission probes and Albanian continuation

The `admission-v2` snapshot runs 24 annotated/live shard jobs across seven
languages on ten bounded CPU clients. Bulgarian, Serbian and Persian use 10,000
full-document pilot pools; other candidates use their existing full-document
pilots. Shard merging unions exact source hashes and forms. At this checkpoint,
Croatian and Slovak have nine supported grammar families and five supported
spelling families each. Croatian doubled-consonant deletion itself remains thin
(14 sentences), but independently sourced observed insertions provide a fifth
supported family (67 sentences, six forms). This is measured support, not a waiver.
Croatian's 31 automatic negative probes passed. Neither result alone is a
linguistic precision estimate or production admission.

Agent inspection found pre-existing errors in some Croatian source sentences
(e.g. `najprodavanija pjesme` and `historicističku filozofija`). The intended
local corruptions still introduce agreement errors, but these originals must not
become accepted clean controls. Source-side GPU audit remains mandatory, and
known examples are to be explicitly excluded from production. Slovak collective
subject agreement is flagged for further investigation before admission.

Albanian native natural training material contributes 11,235 noun analyses,
with original ambiguity retained. A shared explicit opt-in permits morphology
extraction from textless CoNLL-U rows; ordinary source loading still refuses
those records. No sentence text or dependencies were invented. The focused
textless-source regression passed. The native reference grammar supplies the
closed demonstrative paradigm and the adjectival linking-article constraints.
Candidate `lexical-v21/sq` has noun-attached demonstrative rules plus bounded
linking-article gender/number/case rules. The shared operator requires a contiguous
adjective of an overt common-noun subject, exact native features and unambiguous
lexical gender/number; it protects its syntactic context from composed edits.
53 linguistic regression tests passed. A separate one-worker frozen live probe
is running under `albanian-admission-v1`; configured breadth is not yet live support.

The Giellalt Albanian typo file contains a Saami template example, so it was
rejected as Albanian evidence. Its native noun test paradigms are a distinct
resource and are not spelling corrections. Native references and source receipts
are under `wave4/albanian-reference/` (ERIC ED195133 and Agim Spahiu's published
study of press errors). No human linguistic validation has occurred.


Croatian subsequently passed the complete CPU admission gate after agent inspection
of 30 stored examples, with both known bad originals pinned in a production source
review. Full-source preparation retains 165,419 eligible full documents from
202,848 pinned Wikipedia documents (404,601,421 characters). The shared first-release
path created an explicitly empty v1 index. Production is running with 64 workers;
the first checkpoint confirms both known originals rejected (`source_agent_exclusion=2`).
The administrative preparation helper is resumable only for unchanged admission,
source recipe and source hashes. No pairs have been GPU audited or accepted yet.

Dutch was reduced from308 to244 workers to admit Croatian within the308 production
plus12 preparation allocation. Its old frozen checker implementation then hit an
ephemeral-port handoff collision at restart. All240 orphaned Dutch checker JVMs were
identified and stopped; stored candidates remain intact. The shared checker now
reserves each startup port with a separate advisory lock, allowing parallel JVM
startup without duplicate port claims. Twelve focused checker tests passed,
including simulated reuse of a port during handoff. The repaired Dutch runtime also
includes the previously tested connection-close transport fix; same rules and
selection policy are retained. Exact old/new identity migration and process receipts
are in `la_output/v2/wave4-nl-startup-repair-20261003/`.

Slovenian's later negative-test failure was a test-harness error: the same replacement
surface had both accusative-feminine and nominative-neuter readings, and the test
injected the first dictionary reading rather than the pair actually licensed by
the source. Selecting an actually licensed pair makes all31 probes pass. This
changes the safety harness only, not the frozen generator or its coverage evidence.
Both original and corrected reports are retained. Hungarian extra probes preserve
its native `amod:att` subtype and test adjective invariance, object-definiteness
licensing, and native attestation of suffix forms; they do not claim independent
linguistic validation of every inflection.


## Native inflection veto and Persian live-parser diagnosis

Hungarian agent inspection identified dictionary false negatives: `szöveget` is
an attested native inflection, yet both the selected dictionary's Python and C
backends reject it; `dallamat` is rejected by the Python backend but accepted by
native Hunspell. A shared spelling-only veto now rejects replacements found in
native morphology even when the dictionary misses them. It does **not** promote
descriptive forms into clean-source acceptance. A checksum-pinned native Hunspell
backend is an optional language input; Hungarian `lexical-v22/hu` selects Ubuntu
Hunspell1.7.2 (package/library receipt under `wave4/hunspell-native`). This fixes
the backend discrepancy, while the independent lexical veto covers the remaining
dictionary gap. Of52 reviewed Hungarian mappings,51 remain usable under the
stricter veto; one is conservatively screened out. No corrected inventory is
claimed to be a frequency distribution.

A new immutable `admission-v3` batch measures HR/SL/SK/HU/BG/SR with the stronger
spelling veto on six clients. Earlier v2 admission/production evidence remains
versioned and is not passed off as validation of the changed code. Croatian's
existing candidates are preserved for subsequent local/GPU filtering. Sixty-five
focused linguistic, gate, textless-source and checker tests passed before this
batch. Hungarian's three extra safety checks pass after recognizing its native
`amod:att` dependency subtype; the first failing diagnostic is retained.

Persian live diagnostics found two implementation/input mismatches rather than a
lack of source occurrences: offset-preserving SPACE children made every otherwise
simple counted numeral appear complex, and Seraji labels را as PART rather than
ADP. The shared numeral guard now ignores whitespace-only children, while the
Persian-owned marker POS list explicitly permits PART/ADP. The subject/object
and adjacency constraints remain. Descriptive imperfective verb forms also lacked
the native written joiner after می/نمی. A feature-constrained Persian recipe now
inserts it only in finite imperfective indicative analyses, preserving source
spellings in provenance. Subjunctive corruptions additionally require an
imperfective indicative replacement; perfect forms are not interchangeable
endpoints. These fixes need a new Persian bundle and live measurement; no admission
is inferred from the diagnostic.

## Continued admission measurements and allocation

Persian lexical-v23 now applies the documented SPACE/PART and imperfective-joiner
fixes; three CPU probes measure 90,000 sentences under persian-admission-v1.
Albanian lexical-v24 adds 57 agent-reviewed, dictionary/native-lexicon-screened
nonword mappings from published siShkruhet examples and a native-reference-backed
postverbal direct-object accusative rule. This inventory is curated spelling
evidence, not measured error frequencies; upstream redistribution terms remain
unresolved. A 10,000-document Wikipedia sample and two-client, three-shard 90,000
sentence measurement run under albanian-admission-v2. Fifty-five linguistic guard
tests passed, including direct-object versus oblique and fronted-object rejection.
The linking-article families require both sourced closed forms and sentence support;
they are not claimed to have five distinct marker forms.

Serbian safety probes now test the explicit script transform with native Latin,
Cyrillic, capital digraph, mixed-script and unchanged lexical-standard examples.
These test rendering/provenance only, not native grammatical precision. The v3
safety watcher runs separately after each immutable live coverage report completes.

A recent 15-minute production window measured Dutch at241 core equivalents for244
clients and Croatian at28 for64. No currently measured coverage cell exceeded six
hours. These are CPU candidates; admission and automatic guard tests do not replace
GPU audit or human linguistic validation.

Slovenian passed admission-v3 with9 supported grammar and5 spelling families and31
automatic negative checks. Full-source preparation retained144,293 of183,006
Wikipedia documents (418,716,242 characters). Production now runs32 Slovenian and
32 Croatian clients, with244 Dutch clients:308 production plus up to12 preparation.
The rebalance6 receipts preserve exact commands and previous configuration. Known
Slovenian source errors remain pinned exclusions; no candidates are audit-accepted.

Luxembourgish native POS model investigation pinned PeterGilles revision
6fec817727758e4e02980fb3ca01cb556dc89309. The published model has tagger/tok2vec only,
no dependencies or morphology; its model license field is empty. A diagnostic
found a zero-width static-vector table indexed without any rows (also present in
upstream spaCy3.6). Giving that empty-width table one empty row permits POS inference
without adding vector values; this is a diagnostic, not a validated production
parser. Native LOD paradigms alone do not resolve the remaining syntax-admission gap.

Belarusian now has31 screened curated spelling mappings: explicit native textbook
exercise distractors plus9 inflections of one reviewed LanguageTool yakanye error
family. Two further proposed mappings failed native lexical screening and were
excluded. Counts do not imply31 independent error patterns. lexical-v26 and
belarusian-admission-v1 measure the new input on one client. Negative cases check
rejection of ordinary Russian source sentences and exclusion of listed classical
standard/lexical alternatives from the observed inventory. These are limited
automatic probes, not a full orthography classifier or native human validation.

Slovak lexical-v25 conservatively excludes ten collective/quantity subject lemmas
from number edits; the exclusion is agent risk management, not a claim that all
plural readings of those nouns are standard. Fifty-six linguistic tests passed.
The queued two-client slovak-admission-v1 measurement starts only after Persian's
three clients finish, preserving the320-client ceiling.

Persian's corrected 90,000-sentence measurement supports205 counted-noun examples
across52 forms, but object marking remains21 sentences/3 forms and subordinate
mood3/2: it is not admitted. A shared optional source-retrieval group mechanism
now selects existing documents containing language-owned desire/necessity
controllers plus که and balances explicit personal-object phrases. This retrieves
opportunities only; generation still requires all normal syntactic and lexical
guards. No family coverage threshold has been waived.

Croatian reached CPU completion:958,561 retained candidates, no coverage waivers,
ready_for_gpu_audit. Its parser allocation is released (rebalance7); Dutch244 and
Slovenian32 remain production clients. Persian targeted admission-v2 uses six
clients/180,000 sentences. Hungarian admission-v1 remeasures60,000 sentences on six
clients after a native parser diagnostic found ez incorrectly attached as a
demonstrative of a possessor noun. HU nominal rules now reject nmod:att heads.
The source sample also contains a pre-existing gyakoribbak váltak error; it must
be excluded before production.

Bulgarian inspection found a pro-drop clause's postverbal object mislabeled as
subject, risking valid person changes. Nominal person/number rules now require
overt preverbal noun subjects. Native BTB also collapses proximal/distal
demonstratives under lemma този; explicit language-owned subparadigms preserve
deixis. Empty parentheses in extracted originals are excluded. lexical-v28 is
remeasured before admission; earlier v3 counts alone are not sufficient.

Bosnian resource investigation found a useful explicitly supported Bosnian branch
in Apertium HBS (revision5cdea19d229f3a4f6bc9e2a7596e93d71c008c29). Upstream's exact
hbs_BS/ijek transformation yields a separate Bosnian generation lexicon; no
Croatian/Serbian branch is selected. Native dictionary screening and a validated
syntax route are still required. This is morphology preparation, not admission.

Hungarian and Slovak passed fresh admission after parser guards: respectively7/9
supported grammar families and5 spelling families. Production now uses16 clients
each, with NL244 and SL32 (308production+12preparation ceiling). Full-source
preparation retained412,602 Hungarian and183,402 Slovak documents. Agent inspection
covered first two examples per family and pinned1/4 source-risk exclusions.
Bulgarian passed with8 grammar/6 spelling families and21 negative checks; Belarusian
passed9/5 with33 negative checks. Russian-contamination probes additionally verify
native-dictionary unknown words even if an earlier parser-X filter rejects source.
These are limited automatic checks, not a Russian/Belarusian classifier.

Albanian admission remains incomplete. Actual examples exposed relative cila/cili
and genitive aurës misclassified as adjectives. Linked-article rules now require
exact native adjective surface attestations, excluding noun/pronoun/determiner
homographs (2,117 forms from pinned natural training data). No held-out inputs.
lexical-v29 incorporates this guard;61 linguistic/converter checks pass. Previous
adjective counts cannot be reused. Persian targeted-v2 supports125 personal-object
examples across all7 pronouns, but subordinate mood is11 sentences/4 forms; further
controller-focused retrieval is required. Serbian needs a fifth spelling family
at the existing admission floor; no threshold lowered.

A shared Apertium converter now separates generation-eligible forms from analysis-
only, unknown-tag and conflicting-feature veto evidence. Three focused tests pass.
Bosnian hbs_BS/ijek conversion plus native dictionary lemma filtering yielded
2,862,993 grouped analyses (2,141,319 eligible source rows;1,249,165 veto-only rows).
The versioned output is apertium-converted-v2/bs; this is descriptive morphology,
not normative acceptance or validated syntax. Bosnian and Luxembourgish remain
unadmitted while their syntax routes and full breadth are developed.

Rebalance9 launches Bulgarian8 and Belarusian8, reducing Slovenian32→16 while
its volume quotas are essentially filled. NL244 HU16 SK16 remain;308production
and12probe clients preserve the320 ceiling. Persian and Serbian targeted probes
use4 clients each; Albanian lexical-v29 targeted600k remeasurement uses4.

A full-source string search found Hungarian's optional lexical_other and
insert_character tails have only412 matching source paragraphs combined, with
3–18 per evaluation scope/family; pursuing100/1000 floors is likely uneconomic.
Slovak has10,463 matching paragraphs and is more promising. Exact original source
paragraphs/IDs/offsets are replayed first before deciding any production-tail waiver.
Evidence: la_output/v2/wave4-tail-review1-20261003. Admission thresholds stay intact.

Bosnian now has54 screened native textbook spelling contrasts from Halilović's
2004 school manual (explicit margins and exercise/answer-key pairs);17 proposals
failed native dictionary/lexicon checks. These are published curated examples,
not learner-frequency statistics. Names, h-based standard preferences, lexical
variants and Croatian/Serbian error lists were excluded. Native syntax and actual
corpus family support remain unresolved; inventory growth alone is not admission.

Hungarian's412 targeted spelling paragraphs have been fully replayed. Ten optional
lexical_other/insert_character scope floors are recorded as uneconomic tails,
with actual counts retained; no admission threshold or primary grammar family
was waived. Evidence: wave4-tail-review1-20261003/hu-resolution.json.
Slovenian/Bulgarian/Belarusian now replay3308/27155/2277 exact-source paragraphs
for slow spelling families (wave4-tail-review2-20261003); these are opportunities,
not guaranteed eligible pairs.

Albanian lexical-v30 adds14 native-attested feminine adjective base contrasts
and740 dictionary-vetoed masculine accusative analyses from explicitly sourced
native paradigms. The earlier v3 probe is preserved and superseded by v4;
600k sentences are being measured with4 clients. No admission yet.

Luxembourgish bounded-clause recognition remains diagnostic and unwired. Native
LOD conversion was missing many basic words because optional XML subtype
attributes were absent. The exact native category elements remain present; a
revised recipe accepts missing subtypes only for their own explicit POS, while
rejecting foreign categories. The pinned schema confirms optional attributes.
Native syntax evidence is Döhmer2020 (CC-BY-SA4), articles/pronouns/adjective
tables and final-n rule; no German grammar transfer or native human validation.

Slovak targeted replay completed all10,463 paragraphs and resolved both sparse
spelling families in every split without waivers (evaluation lexical_other
212–312, insertion369–575 at inspection). Slovenian replay completed all586
matching evaluation paragraphs;738 unfinished training tasks were correctly
skipped after that scope met its floor. Four optional evaluation lexical_other
floors remain56–87/100 and are closed with explicit source-exhaustion evidence.
No primary family or admission requirement is waived.

Serbian admission-v2 passed9 grammar/5 spelling support and34 negative probes.
Agent inspection quarantined5 source-risk sentences; full-source preparation
retains612,623 documents/930,933,807 characters. Rebalance10 transfers Slovenian's
16 generation clients to Serbian after Slovenian workers exit. NL244 HU16 SK16
SR16 BG8 BE8 =308 production clients, with up to12 preparation clients.
Slovenian completed CPU generation with958,764 candidate pairs, four explicitly
recorded optional spelling-tail shortfalls, and no GPU audit.

Albanian v32 preserves the pinned v30 native morphology while extending only
bounded contexts: finite copulas, non-coordinated genitive dependents of the same
head, and accusative singular feminine object adjective-base number contrasts.
Native noun gender/number unanimity, exact adjective attestations, case alignment
and explicit subject requirements remain.69 focused automatic tests pass. The
v31 attested-only preparation is retained but superseded because it omitted the
existing UniMorph supplement; no probe/admission uses that smaller inventory.

Strict complete-clause diagnostics are too sparse: Bosnian40 recognized spans
per100,118 sentences and Luxembourgish8 per91,658 (many recognized spans are
fragments that downstream source filters must reject). They are not admission
evidence. A separate LB native-POS prefix diagnostic recognizes126/10,786,
annotating only initial subject/finite verb and leaving the tail dependencies
opaque. Inspection exposed expletive et and sentence-boundary fragments such as
Joerhonnert; these must be excluded before any production proposal. The prototype
is still unwired, not a complete dependency parser or native human validation.
Eight parser contract tests pass.

Rebalance11: Dutch generation reached958886 CPU candidates and released244
checker/parser clients; finalization continues. Reassigned production toSR128,
BG64,BE64,HU24,SK24 (304), reserving16 for preparation; total remains320.
Albanian v5 remeasurement now uses8 shards/clients against lexical-v32 and
Wikipedia-targeted-v3. Source retrieval was corrected to include sentence-initial
capitalization and uses an equivalent compact literal trie;2 focused tests pass.
It finds2582 documents matching the rare feminine adjective-base pattern; no
source or grammar acceptance guard is relaxed by retrieval.

Native diagnostic update (2026-10-03): bounded_native is now an explicit shared
parser backend; source preparation/probes preserve it instead of silently loading
another language's parser. This supersedes the earlier “unwired” prototype note.
It remains diagnostic-only, with no admission. Bosnian uses native hbs_BS/ijek
lexical POS constraints; Luxembourgish uses its pinned native POS model and LOD
morphology. Unlicensed tail dependencies remain opaque. Expletive et and bare
nominal prefixes are excluded for LB, with narrowly licensed immediate negation
and adposition/pronoun contexts.72 focused parser/linguistic tests pass; these are
software contracts, not independent linguistic precision measurements.

Native bootstrap/expansion reuse the shared rule compiler/checker without invented
UD training data. LB native-lexical-v2 contains42,214 configured mappings across
nominal and finite-verb contrasts plus46 observed spellings; BS native-lexical-v1
uses its native lexical and54 published spelling inputs. Configured counts do not
establish productive coverage. Native Wikipedia source preparation retains46,489
LB documents and79,699 BS documents (wikipedia-native-v2); the earlier empty LB
v1 failed during profile preparation and is not used. native-diagnostic-v1 freezes
live-only measurement; missing independent reference evidence prevents admission.

The shared compiler permits contextual syncretism only when an independent,
unambiguous nominal head establishes every required feature; ambiguous or absent
head evidence blocks the edit. LB's canonical final-n replacement guard also
blocks forms incompatible with the following sound class. Native descriptive
sources and published examples are agent-inspected, not human-validated.

Dutch finalized958,886 CPU candidates. Hungarian finalized957,860; Bulgarian
reached958,071 and is finalizing. HU/BG generation clients have exited. All23
previous languages plusHR/SL/HU are CPU-complete (26/34), pending GPU audit.
Remaining worker assignment at this checkpoint isSK24,BE64,SR128; freed capacity
is available for targeted recovery/admission work within320 total clients.

29/34 languages are now CPU-complete: SK957,860, BG958,071 and BE958,000 joined
the earlier completions. Belarusian's optional lexical_other tails were replayed
against all2,277 matching source paragraphs twice; final recorded counts are
921 training and49/10/59/79 evaluation. Those five optional floors are waived with
explicit evidence in wave4-be-final-coverage-20261003. This does not waive any of
its9 grammar/5 productive spelling admission families or their primary floors.
Serbian192 clients continue volume/coverage generation; its12,506-paragraph
spelling replay completed. Preparation currentlySQ8/LB12/FA8/BS8, within320.

Native syntax diagnostics exposed implementation/data constraints rather than
production readiness. BS400k probe supported adjective_case only at admission
scale; other families remained sparse. Native ambiguity in opaque tail words is
now distinguished from unknown vocabulary: such words remain POS X, carry no
inferred dependencies and cannot be corrupted; source acceptance additionally
requires native lexical provenance and the existing normative dictionary screen.
Unrecognized clauses/unknown words still fail. Native head Animacy may constrain
modifier readings only when independently unambiguous. BS remeasurement uses
bosnian-diagnostic-v4; no admission/reference claim yet.

LB source-side final-n variants now have matching language-owned replacement
constraints for both kept and elided forms. Canonical LOD forms and derived
conditional allomorphs retain their provenance; they are not free variants.
Nominal subject agreement and simple nominal V2-negation contexts reuse shared
operators with explicit native policies. The government's Kand a seng Sprooch2,
pp46–47, supplies the V2/agreement reference.80 focused automatic checks passed
before the latest diagnostic freezes; no native human validation.

LuxBank revision22305104aee9194ee38cb21a44f6dd8ed15a3bfb supplies an evaluation-only
annotation reference: none of its20 sentences/features were mined for generation
rules or morphology. All20 source-text hashes are excluded from live generation.
The reference probe yields18 alignable records and5 source-eligible sentences;
this is a small reference, not a precision estimate. LB live remeasurement uses
luxembourgish-diagnostic-v4/native-lexical-v8. Earlier native-diagnostic-v2/v3 LB
attempts are preserved as failed/superseded (exclusion schema, then missing nominal
subject policy). Compiler validation now rejects the latter before corpus probes.

Persian admission-v3 achieved5 grammar families (subordinate mood30 sentences/9
forms) and6 productive spelling families with25 automatic safety probes. Agent
inspection found Seraji lemma کرد pooling active کرد and passive شد, plus negated
and mistagged forms. Native form_constraints now keep formal past subparadigms
separate, preserving voice/polarity/tense for agreement edits; کرد→کردند remains,
کرد→شدند/نشد and شد→کردند are blocked. Native sources are UT Austin's Persian of
Iran Today, lesson4 grammar6 (passive), and its Verbal Endings reference. Four
observed source-risk sentences are quarantined. Persian is **not admitted yet**:
admission-v4 reruns the same400k/8-shard source sample with lexical-v34 and8clients,
preserving the pinned orthographic input used by v23. The accidental unnormalized
v33 preparation is preserved and unused.

### Final native breadth probes and targeted Serbian recovery — 2026-10-03

Bosnian admission-v1 measured all10 required grammar families on the complete
pinned Wikipedia source; the thinnest were adjective number55 sentences/41 forms
and verb-governed case65/47. Native ije/je spelling confusion, sourced to
Halilović §§213–221, adds4,748 eligible sentences/1,937 forms and brings productive
spelling breadth to5 families. Valid resulting words remain vetoed. The54 curated
spellings remain independent evidence. Its8-sentence textbook reference has
**agent annotations of native published examples**, not native human UD gold;
those exact source sentences are excluded from production and were not mined for
rules. Safety checks and source inspection remain separate admission requirements.

Albanian admission-v5 completed594,709 sentences; nine required grammar families
pass, including adjective number39/8 and verb government42/31. Determiner gender
has853 sentences but only4 of the required5 forms, so admission remains blocked. Linking articles
cover both forms of the documented closed inventory.16 negative software checks
passed. Agent inspection quarantined literal translations and duplicated/slash
source prose; it is not native human linguistic validation.

Luxembourgish diagnostic-v5 now supports7 grammar families, including50 finite
placement examples/16 forms, but personal-pronoun preposition government remains
3/2. Native dative article government with mat/bei now reuses the shared strict
preposition context, with independent noun gender/number, a uniquely linked
preposition, and alphabetic replacements only (avoiding standalone d’ spacing
artifacts). Admission-v1 measures native-lexical-v11 on the same full source with
24 clients.23 focused native/parser regression checks passed. No admission until
measured government breadth, safety and sample review pass.

Serbian's exhaustive native-lexically-screened doubled-consonant retrieval found
4,018 same-source paragraphs. Production restarted with128 clients and these
paragraphs first. Five optional lexical_other floors are evidence-waived after
its earlier12,506-paragraph replay; doubled-consonant primary floors are not
waived. The29 completed languages remain preserved, GPU audit not started here.

Bosnian passed31 automatic safety probes and was admitted by its exact frozen
runtime. Production started48 clients, initially limited by the large native
morphology memory footprint. Its4 agent-identified source quarantines are bound
into the inventory; GPU acceptance remains pending.

Albanian admission-v5 was correctly blocked by determiner-gender lexical breadth:
853 examples covered only4 forms. Inspection found omitted genitive demonstrative
analyses (këtij/kësaj), explicitly documented alongside their separate genitive
linker in Reference Grammar §3.0, printed114. A versioned descriptive extension
adds those two readings without relabelling parser outputs or changing thresholds.
Admission-v6/lexical-v35 repeats the600k source measurement with24 clients.

Luxembourgish admission-v1 supported8 grammar and6 spelling families; dative
article government achieved172 sentences/11 forms and21 safety probes passed.
Agent review found a standalone apostrophe-contracted article replacement in a
second determiner rule. The alphabetic-target restriction now applies to every
native DET rule, avoiding an extra spacing error. Admission-v2/native-lexical-v12
remeasures unchanged source with32 clients before production admission.

Serbian's final targeted replay completed all173 representative-test and209
challenge-test opportunity paragraphs. Those floors remained76/88, respectively;
other split floors were already met, so their completed-scope paragraphs were
correctly skipped. The two residual floors receive explicit exhausted-opportunity
waivers (not a claim of exhaustive multi-error enumeration). Finalization uses8
clients; volume959,680 candidates. Details in wave4-sr-double-recovery-v2-20261003.

### Shared-filesystem reader contention — 2026-10-03

Bosnian's first48-worker production sample achieved109 pairs/s but only3.1 core
equivalents. Live process inspection found many workers in `wekafs_lock_helper`,
with descriptors for the read-only prior index and shared coverage SQLite files.
Adding workers would amplify that wait. The shared runner now copies the sealed,
checksum-verified prior index to local temporary storage and publishes a small
atomic coverage snapshot there after durable database commits. Workers reread it
for every sentence: no time cache permits obsolete coverage work, and missing or
invalid snapshots fail closed. Candidate rows, controls, completed tasks and
resume counts remain in the durable database. Startup rebuilds both disposable
inputs; an uncheckpointed prior WAL is rejected.17 runner/coverage tests passed,
including immediate volume-to-coverage-to-complete transitions and a missing-file
failure. BS restarted48 workers with only the reviewed runner migration; native
rules/parsers and all stored pairs remain identical. Throughput remeasurement is
pending worker initialization.

The steady BS sample after local-reader migration improved from109 to273pairs/s
(about2.5x); workers then mostly slept behind the parent. Per-task network
checkpoint/metadata writes were the next bottleneck. A second runner-only revision
batches durable commits to at most100 results or1second. Coverage notifications
still publish **after every result**, not on a timer; checkpoint counters and
candidate rows commit in one transaction. Abrupt interruption rolls the current
uncommitted batch back together for replay. This supersedes the earlier description
of notifications only after commits.18 focused checks pass, including the
candidate/counter rollback consistency test. BS remeasurement uses
wave4-bs-batched-checkpoints-20261003 with the same48 workers.

Persian admission-v4 supports5 grammar and6 productive spelling families after
its voice fix, with25 negative probes; final agent inspection retains4 quarantines.
Its exact frozen runtime admitted the language and full-source input preparation
has started. Luxembourgish admission-v2 retains8 grammar/6 spelling families and
21 safety probes after apostrophe-target exclusion; final admission is pending.

Bosnian completed its full pinned source at70,619 candidate pairs, below the
957,860 pool target. `additional-cpu-v1/bs/source-exhaustion.json` records actual
split/family counts: global10-grammar/5-spelling admission breadth does **not** mean
all production split floors were reached. No foreign parser fallback, invented
source sentences or accepted-data claim is used to fill the difference. All80,031
source tasks completed, no checker failures remain. CPU output is available for
later GPU audit; native human validation has not occurred. Campaign completion is
31/34 with BS explicitly source-limited. FA increased128→192 clients, LB64 running,
SQ24 final probe; configured production256 plus preparation reservation64 equals320.

Luxembourgish also exhausted its complete source:46,266 candidates/6,315 unique
clean controls, with explicit unresolved actual split floors in
`additional-cpu-v1/lb/source-exhaustion.json`. No sparse family is relabelled dense.
Albanian admission-v6 now measures all10 required grammar families, including
979 determiner-gender sentences/5 forms after the documented genitive extension;
its6 spelling families and safety probes pass. Final agent inspection quarantines
6 exact source sentences (including previous risks), separately from automatic
coverage evidence; exact-runtime admission is running.

FA192 achieved1,204pairs/s and53.4 core equivalents in its initial production
window. The next runner migration uses128 clients to release capacity for SQ and
a512MiB parent SQLite cache to avoid repeated network page reads; candidate and
checkpoint semantics are unchanged. The64-core host reservation remains enforced
through the campaign affinity list and the320-client ceiling.

SQ admitted and launched192 clients after full-source preparation (61,523 documents,
175,934,197 characters). FA128+SQ192=320 clients; no preparation reservation remains
needed. FA's post-cache live sample reaches2,881pairs/s and125.3 core equivalents
on128 workers, compared with1,204pairs/s/53.4 cores on192 before the cache change.
These are sequential live-source samples, not a controlled identical-input
benchmark. Operational changes retain native rules and checkpoint integrity.

Shared targeted retrieval now accepts language-owned source-recipe phrase groups
(with required licensing markers), plus explicit native personal-object marker
phrases. It preserves exact paragraphs, IDs and split assignment. A focused test
checks licenser+marker conjunction, word boundaries and foreign-language rejection.
FA retrieval targets subordinate mood, personal-object marking and optional
lexical spelling tails; it proposes opportunities, never grants acceptance.

FA's preliminary5-minute window (a full15-minute baseline is not yet available)
projected a27-hour subordinate-mood training floor and zero gains in several
mood/lexical evaluation cells. Rather than waiting for that stall, native-targeted
retrieval scanned all651,054 source chunks and found90,614 exact paragraphs:
28,224 mood opportunities,66,160 personal-object opportunities,1,806 optional
lexical-spelling opportunities (overlaps allowed). Evaluation scopes go first.
FA restarted128 clients on this replay; same frozen rules/parser, no acceptance
relaxation or unrelated coverage-only candidate generation. Receipts and the
pre-recovery window are in wave4-fa-family-recovery-20261003.

Export inspection now traverses complete compressed CPU files with
`scripts/summarize_cpu_breadth.py`, checking language, source/document scope,
clean-control uniqueness and pending checker rows. BS exports70,619 pairs,
11,299 controls;19.8% of pairs contain grammar. LB exports46,266 pairs,
6,315 controls;33.3% contain grammar. Both have0 duplicate controls and0 pending
rows. Family reports distinguish pair count from unique original sentences/forms:
BS verb government65 pairs/65 originals/47 forms; LB finite placement52/49/16.
These are CPU distributions, not accepted training distributions or precision.

SQ recovery found232,347 same-source paragraphs. Shared native-group ranking
prioritizes2,965 exact feminine-adjective-base opportunities before broader
object and linking-article matches, with evaluation scopes first. SQ restarted192
clients; same source IDs/splits and acceptance rules. FA gained subordinate-mood
candidates in all four evaluation scopes (23/35/19/40 at the latest checkpoint).
Its new coverage-only surface guard can reject a paragraph before parsing only
when all required operators have finite literal source inventories and none occur.
Substring matching is deliberately conservative; unknown operators remain
parseable. The optimization is restricted to first-release v2 inputs, preserving
legacy prior-overlap discovery.19 focused runner tests passed; frozen native rules
are unchanged. FA128+SQ192 remain within320 clients.

## CPU campaign closure, 2026-10-03

All 34 CPU outputs are complete. See [the measured completion report](v2-cpu-completion.md) for actual exported sizes, source-limited outcomes, unsatisfied family/split cells and remaining release-balance constraints. GPU audit and accepted-pair selection remain pending.
