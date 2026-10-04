---
type: Reference
title: Campaign scheduling and missing-family repair
description: Bounded CPU queues, JVM limits, Faroese training priority, per-family diagnostics and recoveries in additional-only v2.
status: draft
generated: {by: codex/gpt-6, at: '2026-10-03T08:05:37.443692+00:00'}
---
# Execution changes

All23 production languages were restarted with checkpoint preservation and a
bounded completion-order queue. Generation and checker retries use the shared
scheduler. Per-worker LanguageTool instances now have one checking thread,
one effective JVM processor, and4GiB heap; campaign JVMs use serial GC. Measured
thread counts were about21–22 per server rather than100+; no unrelated service
was modified. A Danish startup port collision was recovered, and checker startup
now has a cross-process lock until Java binds its port. The existing runs use
pinned runtime copies, recorded per language in `config/additional_v2_campaign.json`.

Faroese traverses training documents before held-out documents. This reorders
source processing without relabeling documents, changing source quality filters,
or removing held-out candidates. Re-reading source manifests/completed chunks
makes startup slower. Existing pair/clean-control exclusion and fresh-original
priority remain in force; old originals still enter the fallback stage.

# Missing-family causes and repairs

1. Morphology screening treated a multiword edit span as a single dictionary word.
   It now requires recognition of each source word. Unknown source words still
   reject; ordinary spelling replacements still need to be nonwords. Generator
   licensing and independent source checks remain unchanged. This repairs negation
   order, phrase-boundary spelling and Romanian relative-object-marker candidates.
2. English LanguageTool labels `EN_A_VS_AN` and `SENT_START_THEM` as misspelling.
   Explicit language-owned checker IDs now classify these grammatical diagnostics
   correctly. This is not a blanket acceptance of spelling/style diagnostics.
3. LanguageTool returns no diagnostic for the probed English possessive and Dutch
   pronoun-case errors. Only `en_v2_possessive_slot`, `nl_v2_prepositional_pronoun`
   and `nl_v2_subject_pronoun` have explicit generator-constraint admission when
   the detector abstains. Source errors, spelling checks and other grammatical
   edits still fail closed. Evidence records the exact unaudited rule IDs; these
   are not independently verified grammar corrections and require GPU audit.
4. English progressive-auxiliary deletion was suppressed whenever another rule
   applied. An opt-in v2 profile makes this existing guarded operation available
   alongside other rules. It still requires a root progressive, an overt subject,
   and no surviving finite verb. Legacy defaults remain unchanged. Its approved
   constraint-only admission is also explicitly marked pending GPU audit.
5. Czech consonant-doubling examples depend on rare observed words (`viník`,
   `cenina`). Targeted retrieval found six licensed real source chunks; these are
   queued before normal traversal with original document/split/offset provenance.
6. Icelandic government initially yielded one licensed retrieved example, but its
   original was already in v1 and therefore properly deferred. This is a source
   availability/first-pass issue, not evidence that the syntactic guards should
   be weakened. A narrower finite-governor retrieval is being checked.

Per-family counters now distinguish available edits, generated compositions,
screened pairs and rejection reasons. Measured family counts guide composition
priority, while a singleton remains available for every applicable family.
Targeted retrievals never invent training sentences. Replays have distinct task
keys but preserve pair identity, document identity and source offsets, so the
existing deduplication and v1 exclusions still apply.

# Evidence and boundaries

306 automatic tests passed. They cover scheduler refill/draining, exact migration
identity checks, training-first ordering without relabeling, phrase dictionary
checks, selective grammar admission without hiding other failures, opt-in English
fallback guards, and source-preserving targeted replay.

Live parser/checker probes are agent-authored software diagnostics, not natural
corpus frequency or human linguistic validation. Production recovery counters are
CPU-screened candidate memberships, not unique original counts or accepted audit
results. No GPU audit or upload was performed.

Evidence directory: `wiki/artifacts/campaign-throughput-20261003/`.
Initial all-language launch/migrations: `la_output/v2/campaign-repair-v3/`.
English/Czech/Bokmål/Icelandic targeted updates: `la_output/v2/campaign-family-recovery-v4/`.
Real-source diagnostics: `la_output/v2/family-retrieval-v1/` and `family-retrieval-v2/`.
See [recovery counters](../artifacts/campaign-throughput-20261003/family-recovery.json)
and [automatic test log](../artifacts/campaign-throughput-20261003/tests.log).

# Faroese growth decision

The user subsequently made88,233 accepted pairs a baseline rather than a ceiling.
The running Faroese entry now permits growth toward the common478,930-pair target
(957,860 nominal CPU candidates), subject to available distinct pairs and quality/
coverage. This is an exploratory target, not a promise of sufficient source data.
Training priority, v1 exclusion, document splits, unique controls and grammar/
spelling constraints remain unchanged. The pinned input and resume receipt are
under `la_output/v2/faroese-growth-v5/`; old targets/outputs remain preserved.

# Targeted retrieval findings

Czech:60 retrieved matching sentences,41 raw doubling edits,6 source-licensed
chunks. Four of the six source-licensed originals were absent from v1. Targeted
replay has produced retained consonant-doubling candidates.

Bokmål: the initial broad pattern mostly matched embedded clauses, which the
main-clause rule rightly rejects. Anchoring retrieval to subject–finite-verb–negator
sentence openings yielded34 raw edits in60 matching sentences and23 licensed
chunks;25 licensed originals were all absent from v1. These unmodified source
chunks are queued first, without weakening the main-clause guard.

Icelandic: a first broad retrieval found one licensed old original. A second
finite-governor retrieval examined160 matching sentences, yielding8 raw edits
and2 source-licensed chunks; one licensed original is fresh. Both are queued,
with the old original still deferred to the fallback stage. Government remains
intrinsically thin and is not claimed to have broad realized coverage from these
few examples. Language rules and parser guards were not relaxed.

# Confirmed recoveries and Bokmål tail

All13 formerly zero-yield language/family combinations now have retained CPU
candidates, including Bokmål finite verb placement and Icelandic verb-government
case. Nonzero yield does not establish adequate breadth; Icelandic government is
still very thin. The final counters remain in the linked recovery artifact.

On the user's request, Bokmål now prioritizes test documents: training and
validation volume quotas were already full. Source document IDs and split labels
are unchanged. Its per-error-count volume deficit fell from30,654 to roughly
6,000 in under5minutes; current evidence is in
[the priority receipt](../artifacts/campaign-throughput-20261003/bokmal-priority.json).
Family deficits remain separate from total-volume progress.

Faroese startup also exposed duplicate loading of its large rulebook and lexical
resources. The shared initializer now validates the pinned file hash and loads a
byte-identical candidate/live rulebook once. Its local morphology checker can
reuse the explicitly supplied worker adapter (never across processes); independent
source checking is unchanged. This optimization is deployed to Faroese's versioned
v6 runtime. Other healthy running languages retain their pinned earlier runtimes.
The current root runner writes startup status before traversing sources. Tests
cover pinned-file rejection and explicit adapter sharing;306 tests passed.

# Additional CPU allocation

On 2026-10-03 the user approved another64 generation workers, increasing the
configured campaign budget from266 to330: Faroese6→22, French6→18,
Ukrainian6→18, Dutch34→46, Czech6→12 and Romanian34→40.
Each language resumed its existing checkpoint with its exact pinned runtime,
input inventory and traversal priorities; automatic SHA-256 comparisons confirmed
all six run identities remained unchanged. JVM processor/GC limits remain in force.
Receipts, commands and before/after measurements are preserved under
`la_output/v2/scaling-plus64-20261003/`. This is a resource allocation change,
not linguistic validation; GPU auditing remains deferred.

The final60-second post-startup sample used 278.7 CPU equivalents across330 workers.
Rates below are retained CPU-screened candidates/second, not GPU-accepted pairs.
The30-second baseline and60-second follow-up are short, non-controlled samples;
source mix and checkpoint batching affect them. No linear speedup is claimed.

| Language | Workers before → after | Rate before | Rate after |
|---|---:|---:|---:|
| fo | 6 → 22 | 102.3 | 228.6 |
| fr | 6 → 18 | 0.0 | 62.1 |
| uk | 6 → 18 | 18.8 | 123.5 |
| nl | 34 → 46 | 39.5 | 5.3 |
| cs | 6 → 12 | 58.8 | 82.5 |
| ro | 34 → 40 | 105.5 | 69.5 |

All six resumed writing candidates. Automatic process inspection found the
expected worker counts, no startup tracebacks and unchanged run identities.
The French baseline had no committed batch during its sample, so its ratio is
undefined. Dutch and Romanian do not yet demonstrate a throughput improvement.
Further elapsed production measurements are needed before reallocating again.

# English transport repair and reserved CPU capacity

On 2026-10-03 English's18 workers consumed only about8–9 CPU equivalents.
Workers often waited on local HTTP responses while their single-thread checker
JVMs were also below saturation. A live alternating connection benchmark found
median keep-alive latency67.8ms versus13.6ms with `Connection: close`. This is
consistent with a persistent-connection transport delay; a packet trace was not
performed. All16 full checker responses across US/GB spelling dialects and
correct/incorrect software probes were identical. These are automatic equivalence
checks, not human linguistic validation.36 relevant tests passed.

The shared checker now closes loopback HTTP connections after each response;
cache keys, requests, diagnostics and rejection handling are unchanged. Only
English received this module update in a new pinned runtime, with an exact
identity migration and preserved checkpoints. Other languages retain their
previous pinned checker implementations.

Portuguese had finished both generation traversals and was serially exporting
`pairs.for-audit.jsonl.gz.part`; its roughlyoneCPU was useful gzip/SQLite export
work, not30 idle generation workers. Its generation allocation is now released;
export continues. Volume readiness does not imply all family floors are met.

The active generation allocation is318 workers: Dutch54 (+8), French22 (+4),
Ukrainian22 (+4), Italian8 (+2), English18 unchanged and all others unchanged.
Portuguese is removed from `active_languages` and recorded in
`generation_finished_languages`; its historical worker override is preserved.
Reports now distinguish assigned workers, live workers and actual CPU use.

`scripts/constrain_additional_cpu.py` restricts every configured DaLA supervisor,
worker, JVM and existing thread to320 logical CPUs. The reserved64 logical CPUs
are32 whole physical cores (both SMT siblings), balanced across sockets. This
leaves those CPUs free of DaLA, regardless of thread counts. Future children
inherit affinity; the restart helper applies the recorded affinity explicitly.
Re-run the constraint helper after manually launching a new supervisor.
An automatic post-restart inspection found no thread outside the permitted set.
Receipts, measurements and exact commands are under
`la_output/v2/cpu-reserve-20261003/`. No GPU audit or upload was performed.

Production monitoring caught an important transport follow-up: setting only the
close request header left stale sockets in requests' connection pool. In an
80-request comparison, header-only mode produced20 connection failures, whereas
keep-alive and explicit pool closure both producedzero. Header-only failures
triggered the existing250ms retry backoff, erasing the latency gain. The final
shared `_local_post` buffers the response and closes the session's connection
pools in `finally`, including on exceptions. Median latency was59.9ms with
keep-alive and16.7ms with explicit closure.36 relevant tests passed again.
English was restarted with this corrected module in the `english-final` pinned
runtime; the initial transport attempt is superseded. Checkpointed data and
linguistic settings remain unchanged. See `transport-reuse.json` in the receipts.

After the final transport fix warmed up, a10-second process-tree sample measured
17.77 English CPU equivalents against18 assigned workers (previously about8–9).
All16 response comparisons through the final real `LanguageCheck` client matched
the reference responses. Thus the production idle-time bottleneck is resolved in
this sample; retained-pair throughput still depends on source/coverage yields.

# Strict coverage-only generation

The prior scheduler ranked scarce families but still composed and screened
unrelated candidates after a scope's volume quotas filled. An agent measurement
over roughly63seconds found Finnish, Bokmål, Latvian and Spanish generating
53,818 candidates while retainingzero additional erroneous pairs. This was a
scheduling defect, not an intended coverage policy.

The shared runner now distinguishes volume work from coverage-only work for each
split/view. Once that scope's error-count quotas are full, only atomic edits in
still-deficient families enter composition. No unrelated edits are added to a
coverage composition. Scopes with all family floors met are skipped before
parsing. Within deficient scopes, sentences without an applicable required edit
skip checker calls and clean-control production. Volume-stage behavior and
existing stored clean controls are preserved. The generic language adapters may
still enumerate atomic rule proposals to identify applicable families; unrelated
proposals never enter composition or sentence checking in coverage-only mode.

Workers read committed quota/family state from their language's WAL database
before sentences and candidate checks, so bounded queued tasks refresh their
needs. Pending checker retries use the same eligibility gate. Requests already
in flight when a family fills can finish; parent-side surplus rejection remains
in place. Family floors stay1000 for training and100 for each held-out partition.
No linguistic guard, rule inventory, document split or v1 exclusion is relaxed.

43 automatic regression tests passed, including split-specific transitions,
filtering before composition, skipping irrelevant source checks/controls, live
state refresh and obsolete retry rejection. Versioned restarts preserve each
language's own frozen adapters, input inventory and traversal priorities.
Finished runs remain untouched. All new supervisors inherit the320-logical-CPU
constraint. Receipts live under `la_output/v2/coverage-only-20261003/`.
This changes CPU candidate generation only; no GPU or human linguistic review
is claimed.

Deployment completed for all21 still-generating languages. Portuguese and Faroese
had already finished CPU generation and were left untouched; Faroese's22-worker
allocation was released, leaving296 assigned generation workers. All21 runtime
identities match their explicit migration manifests, with no startup tracebacks.

Live verification over roughly2.6–2.8minutes after restart found only the intended
families generated in the four inspected coverage tails: Finnish lexical spelling
(19 candidates), Bokmål finite-verb placement (5), Latvian verb-governed case (2),
and Spanish subordinate mood (1). All26 newly retained pairs were read from their
SQLite checkpoints and every edit belonged to a family needed in that pair's own
split/view at restart. Fully covered document skips and irrelevant-sentence skips
were also observed. These counts are automatic execution evidence, not linguistic
acceptance. [Live verification](../artifacts/campaign-throughput-20261003/coverage-only/live-coverage-verification.json).

# Reallocation up to the client-worker limit

The user explicitly capped client workers at320, in addition to the existing
320-logical-CPU affinity constraint and64 reserved logical CPUs. Before the
reallocation, DaLA used268.5 CPU equivalents with290 live workers; about40.4 CPU
equivalents were idle inside its permitted CPU set. Finnish had finished
generation and was serially exporting its audit files, so its6-worker allocation
was released.

The30 free worker slots were assigned to Dutch54→70, English18→26, and
Romanian40→46. Total generation-worker assignment is320. Restart commands,
checkpoints, per-language pinned code and inputs are unchanged except for worker
counts; coverage-only filtering remains deployed. Serial export processes are
not client workers but remain constrained to DaLA's320-CPU set. Configuration
records `client_worker_limit: 320`. Receipts and measurements are under
`la_output/v2/rebalance320-20261003/`.

Automatic post-restart checks confirmed unchanged run identities, expected worker
counts and no startup tracebacks for all three rescaled languages. The final
60-second sample observed320 live workers using276.3 CPU equivalents.
[Measurement](../artifacts/campaign-throughput-20261003/rebalance320/after.json).

# Stalled coverage resolution

The20 subsequently identified stalled cells are now either making progress (15)
or explicitly waived (5 Catalan lexical-doubling floors). [Detailed diagnosis,
source retrieval and waiver semantics](stalled-coverage-resolution.md).
