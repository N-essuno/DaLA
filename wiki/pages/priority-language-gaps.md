---
type: Reference
title: Priority linguistic gaps — Nynorsk, Romanian and Ukrainian
description: Source-specific expansion, shared syntactic guards, candidate support across inherited splits and the remaining language work queue.
status: draft
generated: {by: codex/gpt-6, at: '2026-10-02T09:54:06.836820+00:00'}
sources:
  - id: study
    resource: https://hdl.handle.net/11250/2605894
    title: Støfring 2019 — Rettskriving i nynorsk og bokmål
  - id: academy
    resource: https://media.cna.ro/raport_de_monitorizare_limba_romana_sept_2008_c44ba5c927.pdf
    title: Romanian Academy monitoring report, September 2008
  - id: ukrainian
    resource: https://nncpig.pdmu.edu.ua/storage/resources/files/WXcqHard4rkIrMrUOHk4zj1hCzR7cik8eABZIsdp.pdf
    title: PDMU Ukrainian grammar textbook — dative recipients
  - id: german
    resource: https://dict.leo.org/grammatik/deutsch/Satz/Satzglied/Objekt/Dativ.xml?lang=de
    title: LEO grammar — dative objects
  - id: polish
    resource: https://wsjp.pl/haslo/podglad/25622/pomagac/2729386/w-nauce
    title: Polish Academy WSJP — pomagać valency
  - id: evidence
    resource: ../artifacts/linguistic-expansion-20261002/priority-gaps/
    title: Compilation, parser probes, source support and agent inspection
---
Latest all-language implementation and measured follow-up: [all-language gap report](all-language-gap-closure.md). The earlier queue below is historical.

# Implemented priority expansion

This follows the user's instruction to address Nynorsk, Romanian and Ukrainian
first, then the other main linguistic gaps. Shared code implements structural
licenses; lexical controllers, markers and mistake evidence remain in separate
language recipes. Old releases/pairs are preserved. Clean controls remain 50%.
No model audit or upload was performed.

| Language | Added or expanded input | Actual candidate support: train / validation / test |
|---|---|---|
| Nynorsk | 21 screened lexical mappings, up from 2; six spelling mechanisms | 187 / 169 / 156 distinct source sentences in the lexical spelling pilot; 14 / 11 / 13 distinct mappings |
| Romanian | Required object-relative marker `pe care` → `care` | 19 / 24 / 18 distinct source sentences |
| Ukrainian | Verb-governed dative → nominative; nine independently sourced verb lemmas | 15 / 13 / 16 distinct source sentences |
| Polish | Same structural engine, separate WSJP evidence and `pomagać` controller | 11 / 2 / 5 distinct source sentences |
| German | Separate German dative controllers; perfect-clause refinement described below | Initial finite-head pilot: 1 / 0 / 2 distinct source sentences; still sparse |

These are **unaudited candidate opportunities**, not accepted pairs, production
mixtures or natural error frequencies. Retrieval scanned up to 50,000 existing
parents per split and selected up to 100 lexical opportunities per grammar rule.
The Nynorsk spelling pilot used 20 per rule, including lexical spelling rules.
Actual parsing/licensing followed retrieval. Parents retained their inherited
splits, and held-out retrieval used only fixed challenge documents. These results
do not establish representative-view coverage or sufficient final mixture size.

# Nynorsk evidence and safeguards

A primary Nynorsk/Bokmål learner study supplies explicitly Nynorsk-labelled
orthographic examples. `scripts/prepare_nynorsk_spelling.py` extracts only PDF
pages 62–69, verifies the pinned PDF SHA256, and retains page-level provenance.
The official NVA public file endpoint and attribution are in the spelling source
lock. Pupil texts and Bokmål examples are not imported.[^study]

Of 51 raw examples (including the earlier two), 24 were rejected as recognized
words, four on length/identity, and two by an independent Bokmål dictionary veto.
The remaining 21 cover substitutions, insertions, internal deletions, both
consonant-doubling directions and other lexical edits. The Bokmål dictionary
supplies **only a veto**, never Nynorsk error patterns. Its resource checksums and
profile are recorded in the compiled provenance. Current accepted variants must
not become errors merely because a learner study listed them historically.

Six spelling mechanisms occur in the train and test pilot; five in validation.
This is much better evidence of breadth than the lexical count alone. Individual
rare lexical items remain sparse and must not be artificially overweighted.

# Romanian object relatives

The Romanian Academy report explicitly identifies omission of `pe` before the
relative direct object `care` as a recurring grammatical error, separately from
stylistic recommendations.[^academy] The language recipe licenses only a parsed
object relative attached to a noun, an adjacent case marker, and a same-clause
accusative clitic. Subject relatives, interrogatives and arbitrary preposition
omission do not qualify. Relevant tokens are protected during composition.

Real Stanza probes showed that this parser uses `acl` rather than `acl:relcl`.
Both labels are language-owned inputs, with independent relative-pronoun, object,
antecedent and clitic requirements. Positive examples now fire; subject-relative
negative examples abstain. This adds a construction with support in every split,
where the earlier subjunctive addition remained sparse (two train sentences in
this pilot, none held out). Romanian spelling remains too concentrated in
accent/diacritic mistakes to call overall coverage complete.

# Ukrainian governed case and reuse

The Ukrainian textbook lists dative-recipient verbs. Only an explicit subset is
used, including help, thank and telephone; the textbook's exercises are not
training sources.[^ukrainian] Morphological compilation preserves other features
and rejects syncretic replacements. A mapped dative noun/pronoun must attach to
an allowlisted verb and have a **separate explicit subject**. This prevents a
recipient changed to nominative from becoming a valid subject in a pro-drop
clause. Prepositional objects, coordination and complex quantity structures
abstain. Context tokens are protected against conflicting composed edits.

The engine contains no Ukrainian word lists. German `helfen`, `gehören`,
`vertrauen` and Polish `pomagać` are separately evidenced and supplied in their
own recipes.[^german][^polish] Compiled mapping counts are Ukrainian 1,305, German
699 and Polish 15,777; these counts emphatically do not imply comparable yield.
Retrieval uses inflected controller forms from each language's own morphology.

A refinement also licenses participial predicates with exactly one finite
auxiliary and a separate subject; bare participles still abstain. This handles
German perfect clauses without dropping the finite-clause requirement. Its
separate pilot retains the earlier finite-head pilot for comparison. It produced
the same 1 / 0 / 2 source support: this guard refinement did not resolve German
yield. Positive and negative automatic fixtures verify its licensing behavior.

# Validation and remaining sequence

Automatic tests cover language isolation, the omitted-subject trap, adposition
rejection, finite-perfect versus bare-participle clauses, object-relative versus
subject-relative licensing, missing/wrong-case clitics, protected composition
context and retrieval of inflected controllers. Parser probes are agent-authored;
they are not native-speaker validation. Test totals are in the verification
receipt: 246 tests run, 240 passed, six SciPy-dependent skips. `git diff --check`
also passed.[^evidence]

Agent inspection of five deterministic examples each for Nynorsk, Romanian and
Ukrainian found the intended edit mechanisms. One existing Nynorsk source appears
to contain a pre-existing `for å langt` error. This is recorded explicitly: source
quality still needs later audit. The sample is not a precision estimate, and no
human linguistic validation is claimed.

Continue by **actual missing construction/mechanism support**, not a uniform
rule-count target:

1. German: dative yield remains thin; diagnose corpus/controller/parse coverage
   and expand independently evidenced valency before declaring case depth solved.
   Polish now has three-split support but validation needs more distinct contexts.
2. Romanian: add observed non-diacritic spelling and another productive verbal or
   function-word construction. Retain the strict subjunctive guards; do not loosen
   them just to increase counts. Ukrainian: broaden governed constructions and
   check lexical/controller concentration before expanding volume.
3. French: contextual homophones and elision, with guards that exclude valid
   alternatives. Czech/Icelandic/Faroese: finite-person and other verbal contexts.
   Dutch: d/dt and verbal opportunities, not more article rows.
4. Finnish/Estonian/Greek: additional language-specific verbal government and
   spelling evidence beyond the already implemented quantity/vowel generators.
   Swedish: independently evidenced compound boundaries. Romance languages:
   additional verbal/clitic contexts beyond nominal agreement and mood.
5. Danish/English and Nordic remainder: inspect actual fallback/spelling and
   contextual breadth. Recompute representative and challenge support separately
   for every language; caps and 50% controls remain release requirements.

No language is declared fully covered solely on these pilots. Deferred audits,
source-quality review, final selection and per-split balance remain separate work.

[^study]: Nynorsk-labelled vowel/consonant examples only; official NVA OpenFile metadata identifies CC-BY-4.0. No frequency inference from the example list.
[^academy]: PDF page 10, section on `care` versus `pe care`; PDF and checksum retained in evidence lock.
[^ukrainian]: PDF pages 4–5, dative recipients; PDF and checksum retained in evidence lock.
[^german]: Dative-object examples for the three named German verbs; no translation of Ukrainian rules.
[^polish]: PAN WSJP valency explicitly specifies `KOMU` for this sense of `pomagać`.
[^evidence]: Frozen compilation, parser probes, support reports and separate agent-inspection artifact.
