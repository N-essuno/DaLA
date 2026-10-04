---
type: Reference
title: Additional-only DaLA v2 CPU campaign
description: Published-v1 exclusion indexes, fresh-first generation, independent unique controls, Baltic extensions and CPU production launch.
status: draft
generated: {by: codex/gpt-6, at: '2026-10-03T12:00:00+00:00'}
---
# Release contract

V2 adds new accepted correct–incorrect pairs to v1. It does not replace v1 and
must not import or accidentally regenerate a published v1 pair. Start with
previously unused originals from the available source pools; defer old originals
encountered in these pools to a second pass. Originals can have several new
corruptions. Clean-control rows must remain unique per task across v1 and v2.

Aim for 50% clean controls, but continue pair production when unused correct
sentences run out. Clean controls are selected independently: an audited pair's
original may supply one previously unused control, and separately audited clean
sentences can supplement it. A correct target repeated across correction pairs
is not a duplicate clean-control row. Using a sentence once in each of the two
tasks is intentional. Report actual clean fractions by language, split and task.
The family/category caps and 1–6 error-count mixture still apply to erroneous
rows, independent of the clean fraction.

Targets remain 478,930 new pairs per language, except Faroese 88,233, subject to
available compliant material. Exact partition allocations are rounded down to
multiples of 32. The current CPU candidate pool aims at twice each target's
error-count allocation plus rare-family support before the later GPU audit and
balanced selection. This is a candidate-pool budget, not a promise of accepted
release size or a representative natural error distribution.

# Implemented shared path

* `dala/additional_v2.py`: Unicode NFC/whitespace-normalized identities, SQLite
  prior indexes, shared candidate composition and isolated/composed screening.
  Case, punctuation and diacritics are preserved. Read-only connections use
  SQLite page caching and memory mapping; each worker owns its connection.
* `scripts/prepare_additional_v2.py`: scan actual published task files once,
  index pair hashes, clean-control hashes and original/text membership, and
  recover document/split membership through canonical producer records.
  Historical candidate pools are not mistaken for accepted v1. Earlier English
  and Dutch all-split releases are excluded as well as their filtered DFM12 views.
* `scripts/run_additional_v2.py`: reuse pinned language adapters, parser guards,
  dictionaries, rules and the v2 composer. Split long source documents into
  bounded work chunks without changing source document identity/coordinates.
  Fresh sentences precede fallback originals; no inherited pair is imported.
  Candidate and clean-control tables are separate. Quarantine document chunks
  exposing v1 split conflicts, including other generated chunks of that document.
  Preserve checker failures as pending and retry them, never as linguistic
  rejection. Persist completed work and bind resume to inputs/code checksums.
* `dala/selection_v2.py`: additional mode permits repeated originals while
  excluding duplicate corrupted inputs and contradictory correct/incorrect text.
  At maximum feasible size, prefer fresh-source rows before coverage refinement.
* `dala/additional_release_v2.py`: select controls independently, check the v1
  index again, export actual counts and independently validate the package.
  Zero controls is permitted if no unique audited controls remain. Unknown
  document lineage still cannot be exported.
* `dala/clean_audit_v2.py`: separate clean-original correctness contract, reusing
  the shared audit transport/cache. `scripts/dala_v2.py audit --clean-controls`
  accepts a clean JSONL queue; ordinary audit accepts the pair queue. Neither is
  invoked by the CPU campaign. A local screening pass is not model acceptance.

The older diagnostic generation/retention path remains available and preserves
historical records; it does not define the new additional-only release.

# Sources and language inputs

The campaign pins the completed v29 linguistic inputs for the original 21
languages. Danish now has 183,366 document-backed Wikipedia articles, selected
from 295,347 complete source articles using a 600–60,000 character window;
source revision and file hashes are in `la_output/resources/danish-v2/`.
Danish LanguageTool source/spelling diagnostics remain required, but grammar
verification is explicitly generator-constrained pending the GPU audit; lack of
a LanguageTool grammar diagnosis is not evidence that a corruption is valid.
This matches the distinction already made for morphology-based language packs.

Legacy Danish v1 document lineage is still unavailable. New Danish sources have
proper document IDs and v1 text overlap is checked, but complete document-level
disjointness against unrecoverable v1 documents cannot be certified.

[Latvian](latvian-extension.md) adds 11 grammar rules in 9 families, 38 observed
spelling mappings and 3 generators, with 76,621 full Wikipedia documents.
[Lithuanian](lithuanian-extension.md) adds 11 grammar rules in 9 families,
10 observed spelling mappings and 3 generators, with 123,850 full Wikipedia
documents. These languages have no earlier published release in this campaign,
so their prior indexes are explicitly empty. Grammar support—especially overt
first/second-person agreement—is thin in the Baltic Wikipedia pilots. Do not
interpret configured family counts as sufficient production coverage.

# Execution and evidence

Campaign config: `config/additional_v2_campaign.json`.
Pinned inventory: `la_output/v2/additional-production-v1/production-inventory.json`.
Production output: `la_output/v2/additional-cpu-v1/`.
Launch receipt: `la_output/v2/additional-cpu-v1/launch.json`.

23 independent languages, six parser/screening processes per language (138
maximum), CPU threads bounded per worker and CUDA hidden. No GPU endpoint is
used and nothing is uploaded. Language status files record generation,
source/checker rejections, exclusion counts, candidate error-count pools and
family counts. Completion writes separate `pairs.for-audit.jsonl.gz` and
`controls.for-audit.jsonl.gz` queues, plus unresolved checker records. GPU audits,
balanced selection and publication occur later.

285 automatic tests passed, zero skipped, including additional-only identity,
concurrent read-only lookup, reused originals, zero-control export validation,
source-chunk coordinates and clean-audit hash binding. Earlier preflight failures
(missing import, adapter rulebook initialization, duplicate failure bookkeeping,
and Danish legacy split configuration) were fixed before production. The retained
preflight receipts include the failed Danish attempt and its successful corrected
rerun. Bounded preflights and synthetic tests are not precision estimates.
See [implementation receipts](../artifacts/additional-v2-20261003/implementation.json)
and [test log](../artifacts/additional-v2-20261003/tests.log).

No human linguistic validation or GPU audit has occurred for these candidates.
The production campaign is running; final sizes, acceptance rates and selected
split representativeness are not yet established.

# CPU allocation and measured scaling (2026-10-03)

Seven languages resumed preserved checkpoints with exactly128 additional worker slots. Other14 stayed at6. These21 now have254 workers; revised Baltic runs add6 each (266 total). Worker slots are not dedicated CPU cores.

| Language | Workers | Before candidates/s | After candidates/s | Ratio |
|---|---:|---:|---:|---:|
| ro | 34 | 6.5 | 30.5 | 4.72× |
| nl | 34 | 3.5 | 0.9 | 0.25× |
| pt-PT | 30 | 16.1 | 49.5 | 3.08× |
| is | 22 | 14.6 | 30.5 | 2.10× |
| da | 18 | 26.4 | 51.9 | 1.97× |
| en | 18 | 14.6 | 25.2 | 1.73× |
| el | 14 | 23.1 | 78.6 | 3.41× |

Baseline45seconds; after window about7.6minutes, following startup. Source content changes and checkpoint batching make these observational rates noisy. Dutch did not show a sustained benefit: its ordered batch consumption can wait behind expensive checking tasks. The seven increases do not imply linear speedup or GPU acceptance. Actual measured CPU usage across21 was about123–147 core equivalents in the first two post-scaling60-second samples (91 before).

[Measurements](../artifacts/additional-v2-20261003/scaling-128/comparison.json) retain the raw samples. Danish needed one startup retry after a local checker port collision; its current supervisor is1773956. No candidates were deleted.

The original runtime was archived before the narrowly opted-in Baltic person-agreement guard at `la_output/v2/runtime-before-baltic-guard/`. Its entire `dala` code fingerprint and runner match all original campaign identities. For future original21 restarts, use that directory as cwd and the original absolute inventory/output paths. Revised Baltic generation uses the current root runtime and its separate pinned inventory/output under `la_output/v2/additional-baltic-v2/`.

The new Baltic guard permits person corruption with overt nominative common-noun subjects when third-person verb number is unmarked and independent noun analyses establish the number. It never relaxes verb-number corruption.294 automatic tests passed; no human validation or GPU audit. Latvian government has18 corpus-supported sentences/15documents/5governors; Lithuanian6/6/4 and remains thin, including no demonstrated validation-split government example. See the Baltic concept pages for resource and diagnostic details.

# Dutch throughput repair (2026-10-03)

Investigation found two independent overheads. The runner used ordered `pool.map`
on batches of twice the worker count, creating head-of-line result blocking and
batch barriers. Each single-request LanguageTool JVM also saw all384 host CPUs:
one thread dump contained111 GC/G1 threads and2,389.9 CPU-seconds in those threads,
versus717.9 seconds in its text-checking thread. High CPU usage was therefore not
all useful checking work.

The shared runner now uses a bounded completion-order queue, refilling as results
are persisted, and drains already-submitted work when pool targets are reached.
Completion order can affect which otherwise eligible duplicate/surplus candidates
are retained; it does not change language rules, exclusion checks or screening.
A narrow explicit runner migration accepts only the supplied old runner hash;
all other identity fields must remain identical. The migration retains both
identities. Interrupted uncommitted tasks are recomputed normally.

Only Dutch was restarted, with34 workers and20,844 retained candidates preserved.
Its JVM environment is `_JAVA_OPTIONS=-Xmx4g -XX:ActiveProcessorCount=1 -XX:+UseSerialGC`;
Java flag inspection confirmed the effective4GiB heap despite the existing1GiB
command default. Other languages were not restarted or reconfigured. Dutch uses
`la_output/v2/runtime-dutch-scheduler-v2/` as cwd: the original frozen linguistic
runtime plus the new shared runner. `config/additional_v2_campaign.json` records
this runtime and environment for subsequent restarts.

297 automatic tests passed, including tests demonstrating that a slow first task
does not block result delivery/refill, stopping drains submitted work, and runner
migration rejects changes to linguistic code. These are software checks, not
linguistic validation. No GPU audit was started.

Evidence: `wiki/artifacts/dutch-throughput-20261003/`; production launch and retained
checkpoint evidence: `la_output/v2/additional-cpu-v1/nl/scheduler-v2-launch.json`.

The controlled small checker comparison used identical Dutch originals and
corruptions on fresh old/new JVMs. All returned matches and warnings were identical.
Mean per-request wall time was0.322s old versus0.420s new, so this sample does **not**
prove a checker latency improvement. The JVM change fixes CPU oversubscription;
remaining text checking is intrinsically expensive. Production samples after
restart used30–31 CPU-core equivalents for34 workers. Avoid comparing a single
zero-checkpoint interval with a later burst as a claimed multiplicative speedup.

Post-warm-up checkpoint delta: 24.0 retained candidates/s over 167s; latest60-second interval 45.7/s using 30.0 cores. Production remains running. See [result](../artifacts/dutch-throughput-20261003/result.json).

# Other-language bottleneck inspection (2026-10-03)

Read-only post-Dutch inspection found all22 other languages still running the old
batch scheduler. A30-second sample showed Danish3.0 CPU equivalents/18workers
with no checkpoint advancement, English3.4/18, Romanian9.5/34, Greek5.3/14.
These figures support scheduling/I/O investigation, not proof that every idle
worker waits at a batch barrier. Icelandic19.3/22, Portuguese23.6/30 and
Lithuanian5.0/6 were substantially busier. Source-dependent rates fluctuate.

English had2,319 Java threads across18 servers; Romanian5,032 across34. Sampled
JVM dumps contained111/113 GC threads respectively, but only96/19 GC CPU-seconds
versus743/175 checking seconds. Thus thread oversubscription exists beyond Dutch,
but sampled GC cost was far less dominant. JVM tuning should be measured per
language, not assumed to reproduce the Dutch benefit.

Coverage is a separate bottleneck: Bokmål had~925k retained rows but~1.08M quota
surplus discards, near-zero retained throughput in the sample, and19 below-floor
family/split combinations. Faroese had~49.5k retained/~92k surplus: train held
only13.3k/141.2k while each held-out partition was near/above its8.8k target.
This shows a source/split supply imbalance; more CPU alone does not correct it.
Zero-hit configured families also remain (e.g. Bokmål finite verb placement and
word boundary, Romanian relative object marker). Their generation/screening
funnel needs investigation before forecasting coverage completion.

About1TiB RAM remained available, with zero swap use; no checker exceptions had
entered the pending counters inspected. Recommendation: roll out measured
scheduler/JVM improvements, then address source ordering and missing-family
supply before adding workers indiscriminately. No new configuration changes or
restarts were made in this inspection.

The preceding inspection was followed by the [all-language repair rollout](campaign-throughput-and-family-repair.md): all23 now use bounded scheduling and JVM limits; the Faroese training order and missing-family fixes are active. Per-language runtime paths in the campaign config supersede earlier restart paths in this page.

Faroese's earlier88,233-pair target is now a baseline, not a ceiling: the user authorized additional pairs where source capacity permits. Its current inventory explores the common478,930-pair target; see the [growth decision](campaign-throughput-and-family-repair.md#faroese-growth-decision).

## CPU campaign closure, 2026-10-03

All 34 CPU outputs are complete. See [the measured completion report](v2-cpu-completion.md) for actual exported sizes, source-limited outcomes, unsatisfied family/split cells and remaining release-balance constraints. GPU audit and accepted-pair selection remain pending.
