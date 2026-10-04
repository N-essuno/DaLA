---
type: Experiment
title: DaLA v2 CPU completion and observed coverage
description: Final exported candidate counts, automatic integrity checks, source-limited outputs and balanced-release constraints for all 34 languages.
status: stable
generated: {by: codex/gpt-6, at: '2026-10-03T19:38:40.039642+00:00'}
sources:
  - id: results
    resource: /work/mimir/DaLA/wiki/artifacts/v2-cpu-completion-20261003.json
    title: Measured CPU export completion and breadth
---
# CPU stage complete; release stage pending

> Update: Dutch and Persian were subsequently reopened for [additive grammar recovery](dutch-persian-grammar-recovery.md). Counts below describe the preserved original CPU pools.

All 34 languages finished CPU generation and export. Full exported-file traversal verified **29,825,111 candidate pairs** and **5,386,200 clean-control candidates**. No within-language duplicate controls or unresolved checker rows were found; stored document/original scope checks passed.[^results]

These are locally screened candidates, **not GPU-accepted or release-ready training datasets**. Automatic checks, recorded agent inspection and native human linguistic validation are distinct; no native human validation is claimed.

All 11 fourth-wave packs passed their exact frozen native coverage-admission gates. Their prior-release indexes are empty: no v1 exclusion applies. Production-tail exceptions do not waive language admission.

## Exported sizes and candidate composition

| Language | Exported pairs | Clean controls | Pairs containing grammar | Optimistic balanced-size ceiling* |
|---|---:|---:|---:|---:|
| be | 958,000 | 179,669 | 23.1% | 662,848 |
| bg | 958,071 | 174,322 | 20.0% | 575,712 |
| bs | 70,619 | 11,299 | 19.8% | 41,984 |
| ca | 940,694 | 119,492 | 49.5% | 940,672 |
| cs | 947,766 | 121,239 | 30.9% | 879,072 |
| da | 959,046 | 738,335 | 87.5% | 358,208 |
| de | 935,402 | 286,340 | 33.3% | 935,392 |
| el | 944,768 | 114,161 | 38.9% | 944,768 |
| en | 959,449 | 117,922 | 17.2% | 496,352 |
| es | 918,734 | 149,618 | 51.3% | 918,720 |
| et | 944,547 | 222,613 | 19.6% | 555,040 |
| fa | 959,685 | 187,869 | 5.5% | 96,416 |
| fi | 937,768 | 219,398 | 20.5% | 576,832 |
| fo | 797,048 | 20,282 | 30.3% | 724,992 |
| fr | 923,562 | 122,844 | 29.9% | 828,512 |
| hr | 958,561 | 184,869 | 22.8% | 656,736 |
| hu | 957,860 | 176,392 | 10.2% | 293,056 |
| is | 939,946 | 191,768 | 34.9% | 939,936 |
| it | 948,401 | 141,052 | 44.6% | 948,384 |
| lb | 46,266 | 6,315 | 33.3% | 46,176 |
| lt | 958,063 | 88,146 | 22.6% | 649,536 |
| lv | 958,937 | 145,116 | 32.6% | 936,608 |
| nb | 809,100 | 173,358 | 36.2% | 809,088 |
| nl | 864,996 | 151,208 | 10.3% | 81,824 |
| nn | 866,859 | 152,214 | 30.5% | 793,536 |
| pl | 958,512 | 74,103 | 46.4% | 958,496 |
| pt-PT | 762,855 | 21,582 | 33.5% | 762,848 |
| ro | 953,873 | 85,696 | 25.2% | 720,096 |
| sk | 957,860 | 111,307 | 35.1% | 957,856 |
| sl | 958,764 | 179,531 | 27.5% | 790,304 |
| sq | 931,356 | 98,772 | 12.0% | 335,008 |
| sr | 959,680 | 391,171 | 16.4% | 472,256 |
| sv | 941,432 | 72,965 | 39.3% | 941,408 |
| uk | 936,631 | 155,232 | 20.8% | 584,192 |

*Necessary upper bounds, not solver-selected sizes or accepted counts. They use current candidate supply and unchanged release category/family caps; audit rejections, split constraints, error geometry and surface uniqueness can lower sizes further. See the machine-readable derivation.[^results]

## Material limits before release

- Bosnian exhausted its pinned source at 70,619 pairs; Luxembourgish at 46,266; Albanian at 931,356 after all 62,085 source chunks plus 232,347 targeted paragraphs. Their actual split shortfalls are preserved, not labelled satisfied.
- Persian completed 959,685 pairs. All 90,614 configured-opportunity paragraphs were replayed; eight production-floor exceptions retain 435 training and 19–40 evaluation subordinate-mood examples, plus three short lexical-spelling floors. This is not a claim that every possible allomorph/composition was exhausted.
- Several raw pools remain spelling-heavy. Persian has 5.5% grammar-bearing pairs; its present candidate supply cannot support a 478,930-pair balanced release under the existing caps. Other affected languages and optimistic ceilings appear above. Final selection must stay within the caps and return smaller datasets unless additional grammar supply is generated. No release-cap waiver is authorized by the CPU-tail exceptions.
- Counts above come from exported gzip records. Earlier live counters include rows subsequently excluded by document quarantine: notably Dutch 958,886 stored versus 864,996 exported, Bokmål 960,750 versus 809,100, and Portuguese 958,566 versus 762,855. Stored rows remain preserved.
- The JSON report records every actual below-floor family/split cell, including empty cells; admission breadth is not evidence that every eventual evaluation family is dense.

## Execution and validation

The campaign stayed within 320 generation clients and reserved 64 logical CPUs through affinity. Final generation used FA 128 / SQ 192. Native targeted retrieval, local read-only index copies, immediate local coverage notifications, atomic batched checkpoints and larger SQLite caches addressed measured bottlenecks. All generation workers are now stopped.

Validation traversed all 34 exported pair/control/pending gzip streams. Focused runner tests passed 19 checks; export-breadth tests passed 2, native/parser checks passed 23, and native retrieval guard tests passed. These checks do not measure linguistic precision. GPU audit, accepted-pair selection and HF upload remain pending.

[^results]: CPU completion JSON, linked above. Per-language exported-breadth.json files contain unique-original/form counts and family/split distributions.
