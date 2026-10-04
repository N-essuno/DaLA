---
type: Reference
title: Stalled coverage recovery and explicit waivers
description: Same-source targeted retrieval and evidence-backed per-split coverage waivers, preserving observed counts and independent checking.
status: draft
generated: {by: codex/gpt-6, at: '2026-10-03T10:21:12.839365+00:00'}
---
# Result

The20 stalled family/split cells identified in the preceding progress report are
all addressed:15 have newly retained CPU-screened candidates and5 are explicitly
waived. Recovered cells remain active until their requirements are met; recovery
means renewed observed progress, not a claim that their nominal floors are full.
[Per-cell before/after evidence](../artifacts/stalled-coverage-20261003/resolution-result.json).

| Language | Recovered cells | Waived cells |
|---|---:|---:|
| Bokmål | 6 | 0 |
| Nynorsk | 3 | 0 |
| Polish | 4 | 0 |
| Catalan | 2 | 5 |

# Diagnosis and repair

Bokmål still had test-first traversal from its earlier volume recovery. That
starved training and validation coverage. Removed this preference. All four
languages now prioritize source paragraphs selected for their own deficient
families, interleaved across the original split/views. No document is relabeled.

`scripts/retrieve_coverage_tail.py` is shared retrieval code; search patterns live
in language-owned selector files. Patterns only find opportunities. The original
parser, context licensing, dictionary checks, source quality checks, v1 exclusion,
new-pair deduplication and strict coverage-only filter still decide admission.
No grammar or spelling rule, morphology resource or parser guard was weakened.

The scans selected539 Bokmål,506 Nynorsk,953 Polish and651 Catalan source chunks.
Bokmål/Nynorsk scans exhausted their source iterators; Polish filled the bounded
retrieval budget; Catalan reached the120-second search budget. These describe
retrieval, not exhaustion of all possible valid corruptions. A second pass kept
only matching paragraphs returned by the existing paragraph splitter, verifying
every paragraph against its exact original substring and preserving absolute
source offsets. This cut Catalan parser input from8.5M to0.42M characters and
Polish from3.9M to0.55M characters. [Offset and size receipt](../artifacts/stalled-coverage-20261003/paragraph-retrieval.json).

# Catalan waiver decision

The complete active `spelling.duplicate_consonant` inventory consists of just
`contrasenya → contrassenya` and `contrasenyes → contrassenyes`: singular/plural
forms of one lexical item. Requiring1000 training and100 examples in each held-out
partition would concentrate data on that word rather than improve spelling
breadth. The user authorized closing unreasonable requirements. Waived this
family's floor in all five partitions, while preserving every existing example,
the underlying rules and all other spelling-family requirements.

[Explicit decision records](../artifacts/stalled-coverage-20261003/ca-resolution-v1.json)
contain observed counts, nominal floors, reasons and evidence. This is an agent
assessment of coverage value, not human linguistic validation.

# Implementation and reproducibility

The runner accepts an identity-pinned `--coverage-resolution` file. It fails closed
on a wrong language, unknown family/scope, duplicate waiver, or missing reason/
evidence. Waivers affect coverage eligibility and stopping only; they never alter
stored observed counts and cannot waive volume quotas. Status includes the full
waiver records, effective requirement satisfaction, and whether the original
observed family floors are met. Current versions and exact previous/current
identity migrations are under `la_output/v2/stalled-coverage-20261003/`.

44 automatic regression tests passed. All four new runtime identities matched
their explicit migration manifests and had no startup tracebacks. Existing
checkpoints and pinned linguistic inputs were preserved. Client allocations are
unchanged, and all restarted supervisors retain320-logical-CPU affinity;64 logical
CPUs remain reserved. No GPU audit, upload or human linguistic review occurred.

# Second stalled-tail review (2026-10-03)

A second review compared individual family/split counters over a 38-minute
baseline window and found 91 unchanged deficient cells in eleven languages.
The previous Bokmål, Nynorsk, Polish and Catalan recoveries still showed progress.
[Inventory and checker evidence](../artifacts/stall-review2-20261003/classification.json)
and [initial decisions](../artifacts/stall-review2-20261003/decisions.json).

Initially waived 46 cells: very narrow observed spelling inventories (two to five
source forms), Dutch grammar families whose proposed edits were almost entirely
missed by the independent checker, and Icelandic government after repeated
low-yield targeted attempts with its single licensed governor. The remaining
45 cells received fresh source retrieval, followed by exact-offset-verified
paragraph selection. All language rules, source guards, exclusions and checking
requirements remain unchanged. No observation counts were raised to their targets.

After completed targeted replays in Czech, Greek, Ukrainian and Lithuanian,
additional zero-gain split-specific tails were explicitly waived as uneconomic
for this run. Dutch closures used the explicitly recorded completed portion of
its larger replay; pending source paragraphs remain queued for mandatory volume
generation. Two additional training insertion floors (Icelandic: four forms;
Lithuanian: two forms) were waived because recent rates implied about 20 hours
and 19 days primarily to repeat the same small spelling inventory. This is a bounded operational
closure, not evidence that the grammar family is unimportant or absent from the
language/corpus. Rules and existing examples are retained; volume-stage generation
can still produce more. The raw nominal family-floor indicator remains separate
from effective requirements. [Per-cell progress and decisions](../artifacts/stall-review2-20261003/progress.json).

Romanian finished generation requirements and entered export, releasing 46 client
slots: Dutch received 24, Icelandic 6, and Bokmål/Nynorsk/Polish/Catalan 4 each.
Estonian subsequently met volume and family requirements and entered export,
releasing another 6 slots, divided equally between Nynorsk and Polish. There are
still at most 320 generation clients, restricted to the same 320 logical CPUs;
64 logical CPUs remain reserved. Export processes are not client workers but
are included in CPU usage measurements.

ETA calculations use changes in actual volume deficits and individual coverage
cells over the recent observation window. Current waivers are applied to both
endpoints so waived requirements never count as generation progress. Coverage
completion is governed by the slowest remaining cell, not total candidate
throughput or aggregate family-membership progress. Sparse one/few-example
rates produce highly uncertain long estimates; new allocations are not assumed
to scale linearly. GPU audit and export time are excluded.

Automatic checks: paragraph substring/absolute offsets, completed replay keys,
identity-pinned waiver hashes, supervisor worker counts and CPU affinity. These
are operational checks and agent assessment, not human linguistic validation or
GPU acceptance. No new grammar/checker code was needed in this review. Complete
runtime inputs, checkpoints, migrations and source retrieval reports are under
`la_output/v2/stall-review2-20261003/`.

Second-review observed result: **32 of the original 91 cells resumed progress;
59 are explicitly waived; none remain unchanged and required.** Two further
uneconomic training spelling floors were also waived, for 61 new waivers in
this review (in addition to the five earlier Catalan waivers). Recovery means
new CPU-screened candidates, not filled nominal floors or audited acceptance.
The still-required tails in Dutch, German, Italian and Lithuanian can remain
multi-day at measured sparse-cell rates. These are not silently declared done.

Final 60-second resource sample: 279.9 CPU-core equivalents, 320 live / 320 assigned clients. [Resource receipt](../artifacts/stall-review2-20261003/cpu-latest.json).

# User-authorized six-hour cutoff (2026-10-03)

The user expanded the definition of a stalled tail to **any requirement whose
coverage ETA exceeds six hours**. Compared actual per-family/split counts over
approximately 70 minutes, applying existing waivers equally to both endpoints.
The short interval since the previous answer was only about eleven minutes;
using it alone would mistake lumpy low-frequency progress for permanent stalls.

Closed **49 further family/split floors** as explicit waivers: 47 in the first
measurement and two French/Italian mood cells crossing the threshold on refresh.
These follow the preceding targeted source-recovery campaign. We did not weaken
parser/checker guards, manufacture observed counts, delete examples, or remove
rules. These requirements are operationally resolved with real coverage
shortfalls, not linguistically fulfilled. Existing rules can still add examples
where volume generation continues. This is the user's resource/time cutoff,
not a claim that the affected families lack linguistic value.
[Decisions](../artifacts/six-hour-review-20261003/decisions.json),
[refresh](../artifacts/six-hour-review-20261003/decisions-v2.json), and
[per-cell rates and remaining deficits](../artifacts/six-hour-review-20261003/report.json).

Spanish and Latvian had finished; Polish and Lithuanian entered export after
resolution. Confirmed no generation workers in those four trees before releasing
31 slots. Assigned Danish +10 (28 total), Dutch +10 (104), Icelandic +6 (34),
and French +5 (27). The client total remains 320; CPU affinity remains 320 logical
CPUs with 64 reserved. Latvian's source-exhausted finish retains 99 missing raw
family memberships; it is not represented as full coverage. Faroese likewise
retains its earlier source-limited shortfalls. Export is not GPU acceptance.

Automatic verification checked every language's retained-pair and family counts
were nondecreasing, each active waiver hash matched its run identity, all active
supervisors had 320-CPU affinity, and assigned workers totaled 320.
[Health receipt](../artifacts/six-hour-review-20261003/health.json).
No linguistic code changed; no new human validation or GPU audit occurred.
ETAs remain observations, not deadlines: a near-six-hour estimate can drift as
new evidence arrives. Volume ETA uses the slowest error-count/split quota;
coverage ETA uses the slowest still-required family/split cell, not total output.

Post-change 60-second sample: **270.6 CPU-core equivalents / 320 assigned clients**, 320 live workers. [CPU receipt](../artifacts/six-hour-review-20261003/cpu-final.json). No released client slots remained on the final process-tree check.

# Explicit five-minute measurement (2026-10-03)

The user specifically requested coverage ETAs from **the last five minutes**.
Collected six minute-spaced snapshots without changing allocations during the
300-second observation. Endpoint completeness is asserted before calculation;
one intermediate snapshot briefly lacked Ukrainian status and was not used.
Only the two complete endpoints determine rates. We no longer smooth this
user-requested cutoff over the earlier 70-minute window.

**59 additional required family/split cells** had zero gain or projected beyond
six hours in this interval and were explicitly waived under the user's cutoff.
The preceding targeted recovery work remains the context; no language rule or
checker was weakened. A zero count over five minutes is not proof of a permanent
stall. These are operational closures with real retained coverage shortfalls,
not newly achieved coverage. Current waivers are excluded at both endpoints,
so waived deficits never inflate measured generation progress.
[Decisions](../artifacts/five-minute-review-20261003/decisions.json) and
[per-cell rates](../artifacts/five-minute-review-20261003/report.json).

Nynorsk exhausted its generation traversal and entered export during sampling,
retaining its remaining observed shortfall; it was not restarted to claim filled
floors. Bokmål and Catalan entered export after waiver resolution. Italian then
met its remaining volume quota and entered export too. Confirmed worker pools
were gone and exporters were active before releasing their **41 client slots**.
Reassigned German +12 (18), Swedish +8 (14), French +13 (40), Dutch +8 (112).
Total allocation is still 320, with all DaLA threads restricted to 320 logical
CPUs and 64 logical CPUs reserved. No exporter was killed for redistribution.

Volume quotas are not waived by this policy. The same short window showed zero
gain in some Swedish, German and French volume cells, hence no finite full-volume
ETA there. Dutch's slowest held-out volume cell projected about 68 hours despite
faster aggregate production. These are noisy five-minute observations, not
completion promises; extra workers were not assumed to deliver linear speedups.
Coverage estimates for still-required cells were all below six hours at the
measurement endpoint. GPU audit and export duration are excluded.

Automatic checks verified all existing pair/family counts were nondecreasing,
waiver hashes matched runtime identities, CPU affinity remained 320, and client
allocations totaled 320. [Health receipt](../artifacts/five-minute-review-20261003/health.json).
No grammar code changed, no GPU audit, no upload, and no human linguistic review.

Post-change 60-second CPU sample: 179.0 core equivalents, 320 live / 320 assigned clients. All 320 clients were also present in the final process-tree check. [CPU receipt](../artifacts/five-minute-review-20261003/cpu-final.json).

The first CPU sample overlapped Dutch startup. A subsequent 60-second sample measured **264.9 CPU-core equivalents / 320 assigned**, with 306 live clients. [Steady sample](../artifacts/five-minute-review-20261003/cpu-steady.json). Coverage estimates refer to the complete 11:14:33–11:19:33 UTC five-minute window before interventions.

Swedish also completed volume requirements and entered export during the last
CPU sample (its 14 workers were absent from the 306-live-client observation).
Verified its pool was gone, then reassigned those 14 slots: Dutch +8 (120 final),
German +6 (24 final). This makes **55 slots redistributed in the turn**, still
320 assigned. The 264.9-core sample precedes this final redistribution; it is
not presented as a post-restart steady-state result.

# Fifteen-minute coverage review (2026-10-03)

The user switched the requested coverage observation window to fifteen minutes.
Used the existing 11:19:33 UTC snapshot and a new complete snapshot 926.1 seconds
later (15.4 minutes), applying current waivers to both endpoints. Only one active
cell exceeded six hours: Dutch training `grammar.demonstrative_agreement`,
475/1000 observed, +20 in the window, projecting 6.75 hours for the remaining
525 memberships. Explicitly waived this operational floor under the authorized
cutoff, preserving every observed example and all source/checker guards.
Other still-required coverage cells projected below six hours.
[Decision](../artifacts/fifteen-minute-review-20261003/decisions.json),
[per-cell rates](../artifacts/fifteen-minute-review-20261003/report.json).

All 320 client slots were occupied at review time; no finished pool was available
for reassignment. Existing allocation is unchanged. Dutch volume remains a
separate bottleneck: its slowest remaining volume quota projects about 63 hours
in this window, whereas remaining coverage projects about 41 minutes. Volume
quotas were not waived or presented as coverage progress. These estimates
exclude GPU audit/export and do not imply linguistic acceptance.

Automatic checks confirmed nondecreasing pair/family counts, matching waiver
identity hashes, 320 assigned workers, and 320-CPU affinity. No linguistic code
changed and no human review or GPU audit occurred.
[Health receipt](../artifacts/fifteen-minute-review-20261003/health.json).

During final checks, German and French fulfilled their remaining volume and
effective coverage requirements and entered export. Greek exhausted source
traversal with one unwaived shortfall: validation/representative
`spelling.duplicate_consonant` 87/100 (13 memberships missing). Verified no client
workers remained and exporters were active, then redistributed **78 slots**:
Dutch +40 (160), Danish +16 (44), Icelandic +16 (50), English +6 (32). Czech 12
and Ukrainian 22 remain unchanged, totaling 320 assigned. Greek is explicitly
source-limited, not recorded as nominal coverage achieved. This supersedes the
initial no-free-pool observation above.

Post-redistribution 60-second sample measured **251.1 CPU-core equivalents**, 288 live / 320 assigned clients. [CPU receipt](../artifacts/fifteen-minute-review-20261003/cpu-final.json).

The post-redistribution sample included 288 live clients: English had 32 assigned
but its supervisor was CPU-active traversing the resumed fallback checkpoint
before submitting work; no export was open. These slots are retained for the
resuming pool, not reassigned in a way that could exceed 320 when it starts.
