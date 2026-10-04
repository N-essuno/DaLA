# DaLA update log

- 2026-09-21: Renamed the English corpus to **DaLA English — Common Pile**, directory `la_output/english_common_pile_scaled/`, to avoid implying TV2R source material. Updated display metadata, profile, script defaults and documentation; preserved original manifests and evaluation receipts. Data artifacts are unchanged and their checksums were rechecked. The finalizer allows display-name-only profile changes while retaining the original generation-profile hash.

- 2026-09-21: Completed the scale dataset at `la_output/english_tv2r_scale`: 478,930 pairs / 957,860 rows per task (2.67% below the acceptability reference, 2.93% above correction). Splits have 766,288 / 47,892 / 143,680 rows. It realizes 47,073 substitutions and is 12.46 times the prior corpus. All 73 tests, artifact validation, pinned source-span checks and input-hash checks pass; Danish core/profile remains unchanged. Source review flagged 18 erroneous/uncertain originals and four boilerplate cases in 130 pre-curation pairs; affected documents and recurring boilerplate were excluded. All 108 accepted reviewed pairs are unchanged in the final data. The card explicitly preserves provisional checker-screened status; human precision remains unmeasured. See [scale assessment](/pages/english-scale.md).

- 2026-09-21: The scale artifact audit found valid JSON strings containing U+2028 that Python `splitlines()` incorrectly treated as separate JSONL records. Fixed review/validation/upload readers to read physical records; added an export/load/validation regression (73 tests passed). Inspection also found a joined heading/fragment, so final source exclusions now remove ambiguous embedded line separators. Preserved the first written export as pre-audit data before rebuilding.

- 2026-09-21: Full-scale export validation caught two valid token swaps with accented English words (`café`, `façade`) rejected by an ASCII-only independent validator. Aligned its alphabetic-token/whitespace contract with generation and added regression coverage; 72 tests passed. The failed export produced no final dataset. Screened receipts remain reusable under exact, hash-verified validation-only changes.

- 2026-09-21: Started the TV2R-scale English build targeting 492,063 pairs / 984,126 rows per task. Added pinned Global Voices long articles, publisher-license provenance and authors. Shared candidate preparation, indexed equivalent deduplication and checksummed batches support resumption. The 100-document ordinary/batched/resumed comparison matched all 1,550 pairs; 67 tests passed. Initial 70-pair agent review accepted injected errors but flagged 12 originals, recorded as final-selection exclusions. Full-scale results are tracked in the scale evaluation page.

## 2026-09-21

* **Creation**: Established the OKF 0.2 knowledge bundle and [maintenance conventions](/schema.md).
* **Decision**: Recorded the [English contract](/pages/english-contract.md): empirical grammar and spelling, curated Common Pile sources, and both TV2R task views.
* **Implementation**: Added evidence extraction, 92 guarded mappings, pinned source loading, independent-edit composition, document splitting, deduplication, instruction exports and review support.
* **Quality**: Initial source inspection motivated a local LanguageTool gate. Mechanical screening remains distinct from human precision validation.
* **History**: Preserved the superseded EWT pilot and [TV2R findings](/pages/tv2r-and-history.md).

* **Completed build**: Exported 14,103 checked pairs (28,206 rows per task), verified all source spans and artifact integrity, passed 37 tests and recorded [results and limitations](/pages/build-results.md). Three agent-audited source exclusions do not constitute human precision validation.

* **Danish comparison**: Audited active corruption selection: 15 functions, fixed rare-first priority, productive morphological rules, and 74 fixed directed whole-word mappings (45 spelling). Corrected the comparison with the English exact-substitution restriction in [implementation history](/pages/tv2r-and-history.md).

* **Refactor**: Extracted the Danish language pack and generic operators. Frozen-reference testing passed 77,014 rule comparisons and four complete pipeline comparisons with exact row/CSV/RNG equality. Connected productive English grammar through the shared profile API; final amount/diversity/quality assessment follows.

* **Validation finding**: Full productive-English export initially failed on `lectures→lecture`: dictionary forward inflection existed but reverse lemmatization was incomplete. Added a regression and bidirectional dictionary-table validation; no guessed inflection was enabled. Failed staging produced no final dataset.

* **Completed multilingual assessment**: Final productive English build has 18,958 pairs and 2,038 distinct substitutions; 52 tests and full source/artifact checks pass. Family-stratified agent review found three source flags in 70 pairs, excluded in the final build; human precision remains unmeasured. [Results](/pages/multilingual-assessment.md).

- 2026-09-21: Expanded active English spelling from 13 to 72 sourced mappings (66 words), with Cambridge, Merriam-Webster and IELTS IDP provenance. Preserved corpus support counts and used null for list-only evidence. Excluded one checker-undetected candidate. Added evidence-validation and candidate regressions; 55 tests passed. Documented Danish POS-constrained random word deletion/swapping and absence of English random fallback or productive character spelling generators. Completed expanded build: 21,090 pairs, 67 realized spelling mappings; dominant substitution 22.0% overall / 45.3% within spelling. All 72 active spelling mappings passed US/GB screening, dataset validation passed, and a 12-pair agent spot-check found no invalid injected edits. No human precision claim or balancing change.

- 2026-09-21: Added three data-driven productive character mechanisms and two guarded English token fallback operators. Probe caught checker-accepted valid spelling reprogramed; protected variable doubling suffixes and added regression tests. Kept broad legacy POS noise disabled after English spacing and valid-deletion counterexamples. Both dialect lexical evidence is mandatory for productive spelling. Completed final build with 38,434 pairs and 14,912 distinct substitutions. Attested spellings take priority over generated spellings. Six additional source flags from probe/final review were excluded; 55 retained reviewed sources and final edits were rechecked. 65 tests and artifact validation passed. Largest substitution is 9.4% overall; spelling is 74.6% of edits. Danish implementation/profile unchanged against equivalence receipt.

- 2026-09-21: Paused HF release preparation for the requested fresh quality comparison; no upload. Uniformly sampled 100 English final pairs and 100 Danish acceptability negatives, recovering 87 Danish originals by exact paired joins and explicitly checking 13 retrieved deletion/swap counterparts. Agent inspection found English source judgments 80 acceptable / 11 erroneous / 9 uncertain versus Danish 83 / 14 / 3; clearly error-inducing edits in 100 English versus 87 Danish pairs, with six Danish grammar-preserving and seven uncertain transformations. Strict usable pairs: 80 English, 71 Danish. This is not human gold or a statistically established overall ranking. Frozen decisions and provenance are retained in [comparison](pages/language-quality-comparison.md); neither corpus was altered to remove flagged rows. Source screening and English spelling-heavy coverage require further work before a high-quality release claim.

- 2026-09-21: User authorized publication after quality comparison. Uploaded `schneiderkamplab/dala-english-common-pile` publicly with two configurations, 957,860 rows each; all remote file hashes and both streaming loads verified. Card discloses known source-label errors and spelling concentration. See release receipt and [release record](pages/hugging-face-release.md).
- 2026-09-21: User corrected the candidate list to Norwegian/Swedish/Dutch, then selected Dutch. Inspected pinned DynaWord snapshots and actual Dutch data/annotations; began Dutch pack and DynaWord source adapter. Excluded PBL from initial scope due to visible extraction damage; found Dutch LanguageTool uncategorized grammar rules and carrier false positives requiring explicit rule-ID handling and an independent OpenTaal real-word veto.

- 2026-09-21: Implemented Dutch language pack and pinned DynaWord Parquet/annotation adapter. Added OpenTaal veto, Dutch checker rule-ID classification and counterexample guards for die→dat and de reizen→het reizen; fixed source-fragment/quotation/spacing handling and a parser plural false positive. Preserved initial 2,495-pair audit (90/100 strict usable; one supplementary family-label error) and intermediate build. Final pilot: 2,552 pairs, 1,976 distinct substitutions, all six families but 97.0% spelling. New seeded sample: 91/100 strict usable, seven erroneous and two uncertain sources; all 100 injected errors valid, with five previously reviewed originals. Exported 108 agent-accepted pairs separately; neither sample is native-speaker gold. All provenance/task/lexicon checks and 87 tests passed. Recorded limits and next scaling priorities in [Dutch DynaWord](pages/dutch-dynaword.md). No Dutch upload.

- 2026-09-22: Expanded Dutch to 71 entries/nine families using pinned morphology and 50 lexical spellings; selected excellent government and modern EUR-Lex after inspecting six sources. Recovered expanded pilot after fixing dictionary-mapping export validation (96 tests pass): 1,448 pairs, spelling 49.0%, article changes 44.1%. Uniform 200-pair agent review: 187 acceptable sources, nine erroneous, four uncertain; all injected edits valid. All 16 family supplements accepted. Exact ordinary/checkpoint pair equivalence holds on 200 documents. Eligible pool is 10,273 documents; rough source-stratified yield projection is 52k pairs, not English-scale 479k. Recorded remaining production quality/capacity limits and proposed exclusions in [readiness](pages/dutch-scale-readiness.md); no production run or Dutch upload.

- 2026-09-22: User approved the larger Dutch validation build and balance experiment. Added opt-in extraction/pronoun guards and 13 prior audit exclusions; started frozen 1,000-document checkpoint run. Implemented maximal per-split article/spelling caps without changing source pairs. 102 tests pass. Measured 733,575 eligible paragraphs across the selected source pool versus 120,501 at cap 12. Results pending in [larger validation](pages/dutch-larger-validation.md).

- 2026-09-22: Completed 1,000-document Dutch validation: 6,474 screened pairs, 2,325 under per-split article/spelling caps, and 2,312 after excluding 13 newly flagged originals. Fresh uniform audit of 200 previously unreviewed pairs: 188 acceptable sources, seven errors, five uncertain; all injected errors valid. Separate six-pair supplement had one source error. Preserved both measured outputs and audits; final subset is review-informed, not independently re-audited. Full source recovery, spelling vetoes, unchanged-subset/exclusion/cap checks and 102 tests pass. Realized agreement spans 60 verb lemmas and 93 adjective lemmas, but d/dt and relative-pronoun edits remain one example each. Current-depth projection is approximately 48k raw / 16k balanced pairs, not a quota guarantee. [Results](pages/dutch-larger-validation.md). No Dutch upload.

- 2026-09-22: At the user's request, made `nl_scale` the active uncapped Dutch production profile: all eligible paragraphs, other grammar before article-number/article-gender edits, spelling fallback, and no percentage downsampling. Merged all 46 audited source exclusions; retained historical profiles for reproducibility. Targeted paragraph/priority checks pass. End-to-end 20-document probe: 1,019 paragraphs, 342 pairs versus 240 paragraphs/136 pairs for the same capped documents. Article share 36.8% versus 47.8%; full artifact, source-recovery, spelling and exclusion checks pass. Full-corpus generation not launched by this configuration change. [Details](pages/dutch-uncapped.md).

- 2026-09-22: User authorized full-scale Dutch construction with `nl_scale`. Started all 10,273 documents, 103 batches. Added optional identical local checker pooling after measuring the single-process bottleneck; 104 tests pass and 200 real candidates match exactly against single-checker evidence/reasons. A 16-instance cold-cache benchmark achieved 66.2 candidates/s. Production restarted with 32 local instances on the 384-core host; unchanged linguistic checks and source settings, new checkpoint identity. [Run record](pages/dutch-full-scale.md).

- 2026-09-22: User requested 128 concurrency. Stopped the 32-instance attempt cleanly and archived its checkpoints/log; configured 128 local checker instances and 128 concurrent screening workers (two server threads each). Linguistic settings remain unchanged. Restarting the full Dutch build with a fresh checkpoint identity.

- 2026-09-22: Completed full uncapped Dutch build: 188,182 pairs / 376,364 rows per task, 9,537 contributing documents, 64 active rules and 19,892 distinct substitutions. Independent artifact/task/source checks and all 100,269 spelling vetoes pass. Fresh uniform 200-pair agent audit excluding prior reviewed originals: 190 acceptable sources, six erroneous, four uncertain; all 200 injected edits valid. Separate 22-pair supplement entirely accepted. Preserved ten source flags without changing the measured frozen output; no upload. [Results and limitations](pages/dutch-full-scale.md).

- 2026-09-22: User authorized investigating Rechtspraak and Officiële bekendmakingen and starting an extension to English size. Downloaded pinned data/annotations; selected excellent written sources and explicit modern publication headers for official announcements. Added opt-in paragraph-length setting with unchanged defaults, preserved offsets and additional source-risk filters. Started 400-document pilot; prepared deduplicated base-preserving extension/merge toward 478,930 pairs. [Investigation](pages/dutch-legal-extension.md).

- 2026-09-22: Legal-source investigation/pilot completed: 7,685 pairs; first 200-pair audit 180 acceptable sources and all edits valid. Conservative filtering retained 7,543 unchanged pairs. Fresh 50-per-source audit: Rechtspraak 49 acceptable, one erroneous; official announcements 44 acceptable, four erroneous, two uncertain; all 100 edits valid. Excluded all 27 pilot flags, added conservative extraction/segmentation guards and prioritized Rechtspraak 10:1 by document. 108 tests, full base replay and real merge smoke validation pass. Started 128-instance/128-worker extension driver toward 478,930 combined pairs, followed by automated assessment and a fresh sample pending linguistic review. [Details](pages/dutch-legal-extension.md).

- 2026-09-22: User authorized final audit and upload. Audited 200 previously unreviewed pairs from the 478,930-pair Dutch extension: 187 acceptable originals, ten erroneous, three uncertain; all 200 edits valid. Separate 25-pair supplement: one uncertain source, all edits valid. Exported unchanged 478,916-pair release after excluding 14 flags; mechanical validation passed. Preparing `schneiderkamplab/dala-dutch-dynaword` with two chat configurations and explicit quality limitations. [Release record](pages/dutch-hf-release.md).

- 2026-09-22: Published `schneiderkamplab/dala-dutch-dynaword` at revision `a09dffe55c9db956f3ae39ed1916cb2d5dfaff73`: 478,916 pairs, 957,832 chat rows per configuration. Both full local loaders passed; all remote files/sizes/hashes and both remote streaming configurations verified. Card discloses the 187/200 pre-exclusion source audit and 14 removed flags. [Release record](pages/dutch-hf-release.md).
# 2026-09-24 — Six separate language datasets

Accepted separate pl/sv/nb/nn/fo/is datasets; large-language target 478,930 pairs,
smaller-language source exhaustion, and broad grammar/spelling coverage independent
of size. Added pinned corpus/resource inventories, separate standard prompts,
Stanza parser integration, dictionary-screened candidate rules and a six-language
pilot runner. Faroese uses explicit GiellaLT paradigms because FarPaHC lacks lemmas.
Candidate outputs are not independently grammar-checked or release-ready. See
[contract and remaining gates](pages/six-language-expansion.md).

- 2026-09-24: Expanded six-language candidate preparation with SGJP, SALDO, separate Bokmål/Nynorsk Ordbank, BÍN and Faroese GiellaLT normative generation. Fixed Nynorsk tag conversion and syncretism guards; source audits added agreement/extraction checks and optional Polish/Swedish original-sentence LanguageTool screening. Earlier pilots are superseded; all-source audit pilots are running. 119 tests passed before the last audit-driven changes. No new production or HF publication claim. See [six-language expansion](pages/six-language-expansion.md).

- 2026-09-24T06:40:48.770004+00:00: Started six full candidate builds (100 parser workers), with a detached automatic validation/isolation/coverage finalizer. 122 tests, Danish 77,014 comparisons, 206-pair fragmentation/resume equivalence and all six semantic conformance suites pass. Corrected Faroese Wikipedia source tag before launch. Outputs remain candidates awaiting final linguistic audit; no HF upload. See [live run and evidence](pages/six-language-expansion.md#full-candidate-run-scale_v1).

- 2026-09-24T06:46:55.753368+00:00: Early full-run audit flagged two of 36 inspected pairs. Fixed systematic Polish/Icelandic seed-limited surface-analysis gaps by native-lexicon closure; PL/IS scale_v1 superseded by scale_v2. Polish ambiguity regression passes. Swedish resumes after checker transport failure. Added final selection review exclusions, tested on a separate 246→245-pair smoke output. See [audit and replacement runs](pages/six-language-expansion.md#early-scale-audit-and-replacement-runs).

- 2026-09-24T08:15:06.429442+00:00: Status inspection found nb/nn/fo receipt-publication races and pl/sv checker transport failures. Fixed atomic publication/future synchronization and bounded per-request retries; all 125 tests pass. Verifying unchanged checkpoint batches into explicit recovery runs with old/new code provenance; original runs retained. See [recovery](pages/six-language-expansion.md#2026-09-24-checkpoint-recovery).

- 2026-09-24T08:16:11.670446+00:00: All six verified checkpoint sets migrated and recovery_v1 builds/finalizer launched. Fresh 206-pair ordinary/fragmented/resumed outputs equal the pre-fix canonical pairs; 125 tests pass. Current-run pointer recorded; no linguistic changes or uploads.

- 2026-09-24T08:20:21.801627+00:00: Recovery builds continue; screened output realizes 8–12 grammar families per language plus spelling. Audited 65 family-stratified examples: 58 provisional accepts, five rejects, two uncertain; seven flagged originals queued for final exclusion. Not a precision estimate or human validation. See recovery_v1/live-audit artifacts.

- 2026-09-24T09:17:05.606288+00:00: Bokmål completed 478,930 candidate pairs and Faroese exhausted selected sources at 88,237. Both automatic artifact/task/provenance validations passed. Fresh 40-pair agent audit provisionally accepted 39 and flagged one uncertain source; native dictionary evidence resolved another concern without exclusion. Other four builds continue; final isolation/audit pending.

- 2026-09-24T10:37:33.381939+00:00: User requested Nynorsk cap478,930 without deletion. Full871,199-pair pool and checkpoints preserved. Creating separate 80/10/10 capped export and configuring final isolation to select the same cap from the full reservoir. No generation changes.

- 2026-09-24T10:41:55.364186+00:00: Completed and validated separate Nynorsk478,930-pair export (383,144/47,893/47,893). Full871,199-pair pool unchanged; all eight grammar families and spelling retained. Final assembly configured for the same cap.

- 2026-09-24T10:53:05.750871+00:00: Applied Icelandic478,930 stopping target and64 parser workers for each active language (PL/SV/IS). Checksum-verified batches migrated to scaled64_v1 without deleting originals or changing linguistic inputs; builds/finalizer relaunched. Completed datasets remain preserved.

- 2026-09-24T11:02:51.222579+00:00: Found and fixed lazy executor startup on checkpoint-heavy resumes. Explicit prestart is pinned in scaled64_v2 profiles; all126 tests and206-pair equivalence checks pass. Relaunched PL/SV/IS with64 parser slots each and478,930 targets, preserving earlier checkpoints. Final live process-count verification underway.

- 2026-09-24T11:05:23.143417+00:00: Verified64 live parser processes each for PL/SV/IS (192 total). Icelandic stopping cap and all three split targets confirmed. Current-run pointer and PID evidence updated; all existing datasets/checkpoints preserved.

- 2026-09-24T11:31:20.050329+00:00: Paused PL/SV/IS and finalizer at user request; no live owned processes remain. Preserved123,655 /164,392 /128,744 selected pairs and all checkpoint files. Last committed batch checksums verified; resume commands and process history recorded in scaled64_v2/pause.json.

- 2026-09-24T11:38:05.903093+00:00: User requested resume. Verified unchanged code/profiles/resources and worker-pool pins; relaunched PL/SV/IS scaled64_v2 and finalizer from preserved checkpoints with64 parser workers each and478,930 targets. Previous pause/launch receipts archived; nothing deleted.

- 2026-09-24T14:09:14.369762+00:00: Diagnosed PL/SV local-port exhaustion from retained per-batch checker sessions. Added pinned persistent screening threads;128 tests pass and160 live checks have identical responses (161→9 retained sessions with8 threads). Preparing verified-checkpoint PL/SV restart; Icelandic continues unchanged.

- 2026-09-24T14:10:44.513749+00:00: PL/SV resumed as screening_v1 from7,764/7,652 verified screened batches, preserving225,852/336,166 selected pairs. Finalizer restarted with updated run mapping; IS remains live with64 workers. Active launch receipts recorded for both supervisors.

- 2026-09-24: User requested128 parser workers for remaining Polish/Icelandic builds; preserving checkpoints and478,930 caps in scaled128_v1. Swedish finished. Added explicit runner worker-count override; three pool tests passed.

- 2026-09-24: Scheduled user-requested Icelandic128→256 worker handoff after successful Polish completion. Preserves checkpoints, linguistic settings, and478,930 cap; watcher is included in pause receipts. Three orchestration tests passed.

- 2026-09-26: Surveyed and ranked23 additional European languages for DaLA grammar/spelling readiness. Recorded primary resources, observed versus synthetic evidence, MultiGEC redistribution limits and provisional family targets. Recommended first group: German, Czech, Ukrainian, Italian, Spanish, Estonian. Resource research only; no new language precision validation, builds or uploads.

- 2026-09-26: User confirmed promoting French to the first implementation group (tier A), alongside German, Czech, Ukrainian, Italian, Spanish and Estonian. Updated wiki and structured survey; provisional rank7 and unresolved access/linguistic checks retained.
- 2026-09-26: Reassessed Portuguese varieties separately: pt-PT11/B, pt-BR12/B (24 ranked language/variety entries). Added Brazilian spelling research, constructed benchmark, CoGrOO and clean-source leads; distinguished observed errors, constructed pairs, scored essays and corpus size. Preserved French promotion. Agent research only; no human linguistic validation or production-yield claim.

- 2026-09-26T06:29:53.028942+00:00: Completed twelve European candidate pilots (de, fr, es, it, cs, pt-PT, fi, et, ca, el, ro, uk), 9,346 pairs. Reused pair pipeline/MorphologyPack; extracted shared compiler, added annotated-source and configurable lexical backends, isolated language inputs and standard checks. Inspected212 pairs (192 provisional accepts,8 rejects,12 uncertain), excluded20 originals and rebuilt. All twelve artifacts validated;139 tests pass; existing Nynorsk mappings/semantics preserved. No native linguistic validation or upload. Small/missing coverage and split cells are explicit in the pilot concept.

## 2026-09-26 — CPU expansion of European pilots

Continued all authorized non-GPU preparation using the shared pipeline. Downloaded all twelve CPU parser packages, pinned independent Wikipedia/Europarl source pools and language-specific UniMorph evidence. Added a shared canonical source adapter, unknown/ambiguous-analysis vetoes and opt-in exact-offset isolation of contracted sentences. Mined training-only German/Czech/Ukrainian corrections; agent-reviewed 47/50/2 nonword maps respectively. Kept checker-authored fixtures distinct from observed data. Source-only diagnostics passed automatic validation; expanded diagnostics and independent checker outcomes are recorded in [the experiment](pages/european-cpu-expansion.md). No native validation, GPU inference or publication.

Completed CPU expansion assessment: **3,032 selected candidate pairs** (1,081 grammar, 1,951 spelling), splits **2,442/253/337**, all twelve languages nonempty in all splits. Greek used 1,000 articles and pt-PT 252 sitting groups; the original annotated pilots remain preserved. Final source review and observed-map priority were applied through shared generation/export code. **158 tests passed**, twelve selected datasets passed mechanical validation, pinned resources verified, Nynorsk mappings unchanged. Observed-map export regression tests cover capitalized forms and mapping-only rulebooks. Native validation and documented family/source coverage gaps remain. See `wiki/artifacts/european-expansion/current.json` and [the experiment](pages/european-cpu-expansion.md).

## 2026-09-26 — Grammar-family gap diagnosis

Distinguished six zero-mapping families from 22 configured but unrealized families. Identified Finnish POS, Romanian set-valued case and Ukrainian feature-applicability bottlenecks; recorded a read-only Ukrainian compiler counterfactual and finite-agreement context restrictions. Proposed targeted fixes and per-gate diagnostics; no rulebooks/datasets changed. See [CPU expansion](pages/european-cpu-expansion.md).


## 2026-09-26 — Grammar coverage fixes and complete CPU input preparation

Implemented opt-in set-valued morphology, conditional feature applicability,
Finnish attributive pronoun licensing, conservative noun subjects, explicit
pronoun features and per-gate diagnostics in the shared pipeline. Language
inventories remain separate inputs. Added pinned French/Portuguese nominal
lexicons with ambiguity vetoes and independent standard dictionary checks.
Fixed a native Voikko concurrency failure and verified serial/parallel replay.

Completed targeted CPU pilots and independent final exports: 30,897 pairs,
97/98 configured grammar-family cells; Czech person agreement remains unselected
after source-quality exclusions. Preserved all earlier versions. Recorded 140
agent judgments and prepared 518 blank native-review rows. Prepared all 87 pinned
Wikipedia shards and all eligible Portuguese Europarl sittings: 13,123,130 full
source documents, with resumable 478,930-pair CPU profiles for each language.
Full-size generation was not launched. No GPU use or upload. 165 tests passed;
Danish tested-engine hashes and Nynorsk mappings remain unchanged; Finnish
checkpoint replay reproduced exact pairs. See [coverage preparation](pages/european-coverage-preparation.md)
and `artifacts/european-expansion/coverage_final/` for receipts and limitations.


## 2026-09-26 — Full European candidate generation launched

Started `european_scale_v1` for all twelve languages with 192 CPU parser workers
in total (16/language), one parser thread each, no document cap and 478,930-pair
per-language targets. Fresh profiles and checkpoints preserve earlier results.
Reused checksum-pinned parser startup and persistent screening helpers; their
three focused tests passed. Supervisor startup was confirmed for all twelve
language jobs. Run receipt: `artifacts/european-expansion/european_scale_v1/launch.json`.
Generation is running; these are not completed or human-validated datasets.

Startup health check confirmed all twelve languages producing checkpoints, all 192 parser workers alive, and 17,952 retained pairs at 2026-09-26T10:36:24.700122+00:00. Interval throughput is recorded in the run's status history; startup rates are not a production ETA.

- 2026-09-26: Inspected production yield differences. Confirmed whole-sentence
  rejection of multiword expansions and overlapping opaque-sentence/length
  counters; corrected interpretation of reported sentence throughput. Recorded
  shared-parser recovery and profiling recommendations in European coverage
  preparation. Active builds and pinned generation code remain unchanged.

- 2026-09-26: Implemented opt-in contraction recovery in an isolated code snapshot,
  preserving all active production code hashes. Added exact-span and controller
  guards, separate diagnostic caches and optional reuse of the checker pool.
  Paired diagnostics recover additional French, Italian, Greek and pt-PT pairs.
  Audited 120 checker-rejected and 33 recovered examples as agent inspection;
  recorded source exclusions without changing active profiles. See European
  contraction recovery for counts and limitations.

- 2026-09-26: Contraction recovery validation completed: 172 tests passed; all four candidate exports passed independent validation. Saved a patch that passes apply-check, four separate next-run profiles, and a one/two-server checker compatibility result (40 identical diagnostics). Main production code remains unchanged.

- 2026-09-26T13:26:13.690537+00:00: Installed the remaining shared throughput improvements; all twelve paired parser checks and 178 tests passed. Stopped v1 with 1,797,691 retained pairs, migrated verified batches with explicit generator provenance, and launched v2 with 192 parser workers across eleven languages. Finnish stays complete; Portuguese recovers from its exhausted legacy source pass. See European campaign upgrade.

- 2026-09-26T13:27:54.712596+00:00: Verified v2 resume health: all 192 parser workers alive; all eleven resumed languages generating after replay; Portuguese recovery pass active. 1,820,152 retained pairs including completed Finnish; no reported failures.

- 2026-09-26T18:28:07.996225+00:00: Investigated German/Estonian final validation failures: 46/1 invalid screened edits caused by ß case folding. Confirmed Greek final-sigma dictionary false rejections and case-folded resource forms. Checked HF inventory: Finnish, Catalan, Czech and Spanish remain local only. Recorded evidence and repair scope in European orthography investigation; running code and datasets unchanged.

- 2026-09-26T18:58:00.560436+00:00: Installed shared orthographic normalization and rebuilt pinned DE/ET/EL evidence. 188 tests and three independent pilot export validations passed; paired Greek yield 37→374 on 100 documents. Reproduced Ukrainian accent/LanguageTool offset crash, quarantined only its exact original, preserved 189,558 screened rows with lineage. Launched corrected DE/ET/EL builds, Ukrainian continuation and unchanged frozen-code French resume (156 configured parser workers). Portuguese/Romanian completed at accepted shortfalls 436,051/377,246. See European orthography investigation.

- 2026-09-26T18:59:33.225120+00:00: Confirmed all 156 replacement parser workers alive and Ukrainian screening beyond its original failure, with exactly one documented source-checker quarantine. Status reporting preserves French counts during unchanged-checkpoint replay.

- 2026-09-26T20:23:00.595166+00:00: Measured checker bottlenecks (~41 actual logical cores, 76 allocated parsers). Resized FR to 20 parsers/4 checkers, UK to 72/6, and Greek to 40/4 with preserved checkpoints and lineage. Started user-authorized adaptive checker scaling on measured queues, CPU headroom and throughput. Active campaign is checker_scale_v1; controller is registered in the active pointer.

- 2026-09-26T20:25:44.174998+00:00: Extended authorized adaptive scaling to parser bottlenecks as well as checkers. Replacement controller grows the limiting stage under a 90% host CPU budget and memory headroom, with stage-specific plateau detection. Four focused policy tests pass. Verified FR20/4, UK72/6, EL40/4 parser/checker processes alive and generating; prior checkpoints retained.

- 2026-09-27T05:26:40.369389+00:00: Implemented shared fail-closed checker resilience after Ukrainian stopped at 236,958 pairs. Live replay of the exact crashing sentence now rejects/audits it and continues to a successful control without caching failure. Preparing preserved-checkpoint continuation with 128 parsers, 16 checker JVMs and 128 screening clients; outage and failure-budget guards remain hard failures. See checker resilience.

- 2026-09-27T05:28:24.755321+00:00: 201 tests passed. Verified and preserved 13,736 candidate batches / 248,382 screened rows, and launched Ukrainian checker_resilient_v1 with 128 parsers / 16 checkers / 128 screening clients. All 16 checkers started; checkpoint reconstruction is pending. Registered Ukrainian-only adaptive capacity controller in the active pointer.

- 2026-09-27T05:29:07.272063+00:00: Verified all 128 Ukrainian parser workers and 16 checkers alive; checkpoint reconstruction is advancing with 236,958 retained pairs preserved.

- 2026-09-27T10:30:20.772554+00:00: Confirmed Ukrainian completed at 478,930 pairs and passed export mechanical checks. One automatically rejected checker-crashing sentence; no parser/checker workers remain. All twelve European candidate datasets locally complete (PT 436,051, RO 377,246; ten others 478,930 each). Release audits/uploads remain pending.

## 2026-09-27 — Borrow existing GPU pool for twelve-language audit

Confirmed eight live Gemma servers at localhost:8600–8607 with GPU memory
utilization 0.45; reused without server changes. Implemented a canonical-pair
adapter around the existing HRM persistent audit queue. Completed a 288-pair
smoke test and 36 agent-authored controls; three infrastructure tests passed.
Found model explanation errors during agent inspection, so judgments remain
review signals and cannot automatically remove rows or approve a release.
Started a resumable audit of all 5,602,597 pairs with 32 clients per endpoint.
See [European pair audit](pages/european-pair-audit.md) for receipts and limits.

## 2026-09-27 — Increase audit concurrency

At user request, drained and resumed the canonical-pair audit with 64 clients per
server, 512 total. Preserved 322,083 completed judgments and all pending/failed
jobs; archived the configuration-only migration and previous launch receipt.
The existing eight vLLM servers were left unchanged. See
[European pair audit](pages/european-pair-audit.md).


## Server outage detected 2026-09-28T13:35:22.567639+00:00

All eight borrowed endpoints (8600–8607) refused connections during a status
check. Gracefully stopped the audit client to prevent consuming retries during
the outage; the borrowed servers were not modified. Preserved 5,518,894
completed judgments and 22,329 failed jobs. Client alive after drain:
False. Evidence: `artifacts/european-audit/20260927/server-outage.json`.
The main pass is incomplete and its earlier ETA no longer applies. Recovery
requires healthy endpoints and an explicit retry pass for failed jobs, including
connection failures and truncated responses. Original dataset rows remain intact.

## 2026-09-28 — Resume audit after server restoration

Verified all eight existing endpoints and resumed the unchanged audit client at
64 requests/server. Archived and reset 16,658 transient-error jobs (including
16,460 exhausted failures); preserved all 5,518,894 completed judgments.
The remaining 5,869 truncation/JSON failures still need separate recovery.
See [European pair audit](pages/european-pair-audit.md) and its recovery receipt.

## 2026-09-28 — Increase audit to 256 requests per server

User-requested increase to 2,048 concurrent requests total. Raised the CLI
ceiling, preserved the earlier frozen client and archived configuration changes.
Gracefully drained and resumed with all 5,541,209 completed judgments intact.
Three infrastructure tests passed. See [European pair audit](pages/european-pair-audit.md).

## 2026-09-28 — Main audit complete; recover exhausted responses

Confirmed the main audit finished all 5,602,597 pairs, with 5,596,599 judgments
and 5,998 exhausted failures. Archived and requeued only failures with a larger
2,048-token response allowance, preserving existing judgments and prior errors.
See [European pair audit](pages/european-pair-audit.md) for provenance.

## 2026-09-28 — Halve recovery concurrency

Set 128 requests per server as requested. The preceding pass had already exited;
archived and requeued 433 disconnected requests, preserving 5,598,242 judgments.
The 3,922 truncation/JSON failures remain unresolved. See
[European pair audit](pages/european-pair-audit.md).

## 2026-09-28 — Exclude unresolved pairs from release

At user request, marked the 3,922 discussed persistent truncation/JSON failures
as `audit_unresolved` release exclusions; preserved all originals and audit
history. Wrote machine-readable pair-ID exclusions for future task exports.
See [European pair audit](pages/european-pair-audit.md).

## 2026-09-28 — Prepare audited DaLA releases and DFM12 additions

Prepared and mechanically validated twelve passed-only European HF packages
(4,738,657 pairs). Inventoried the 14 existing audited DFM12 DaLA packages for
8 earlier languages. Began isolated training-only DFM12 screening/tokenization
using shared code, with a new guarded local-additions build interface. No upload
or live sampled-corpus replacement. See [audited release integration](pages/audited-release-integration.md).


Completion: all 24 new DFM12 task components are registered and tokenized:
15,194,140 train rows, 1,265,448,830 tokens, zero tokenization drops. All twelve
HF packages retain every parent corruption family. Final manifest and source
hash checks passed; upload remains pending.

## 2026-09-28 — Publish twelve accepted-only European DaLA packages

User explicitly authorized upload. All twelve public Hub repositories verified
by exact inventory, size and content hash, covering 4,738,657 retained pairs.
Corrected Portuguese card taxonomy to pt + BCP47 pt-PT without changing data;
updated DFM12 metadata pins. All twenty non-Danish language variants now have
published accepted-only versions. See [release integration](pages/audited-release-integration.md).

## 2026-09-28 — Commit multilingual implementation and evidence

Prepared the `multilingual` branch for publication: language-driven pipeline,
Danish compatibility, multilingual resources, tests, audit/release scripts and
OKF evidence. All 205 tests passed with `/tmp/dala-six-venv/bin/python -m unittest
discover -s tests`; wiki validation passed. Generated datasets, upload staging,
bytecode and bulky runtime logs remain local/ignored. Durable Hub publication
receipts and the DFM12 completion summary are copied into
`artifacts/european-release/`. HRM-Text integration changes belong to its separate
repository and are not included in this DaLA commit; that worktree also contains
unrelated uncommitted DFM12 framework and training changes.

## 2026-10-02 — Assess coverage across all 21 languages

Compared the HRM-Text training-error report with DaLA configurations and released
rule inventories. Added [the coverage assessment](pages/language-coverage-assessment.md),
reproducible summary script and checksum-bound JSON/CSV evidence. Distinguished
observed lexical mappings, character mechanisms and linguistic families;
quantified spelling concentration and scarce grammar contexts. Included four
Dutch targeted grammar labels omitted by the report's generic allowlist, while
retaining Danish får/for as a separate real-word confusion.

Agent recommendations prioritize recovery of rare grammar, broader syntax,
attested spelling, source diversity and independent review over bulk generation
or generic random fallback. Automatic checks confirmed all 21 summaries and
matched the twelve newer languages' observed rule IDs, grammar-family sets and
spelling operators to released inventories. No new linguistic sample or native
review was performed; no generation configuration or published data changed.

## 2026-10-02 — Coverage-controlled v2 implementation and preservation

Implemented shared composition, strict isolated/composed audit admission, joint
selection, split views and independently validated exports with 50% clean
controls. All 21 languages have CPU pilot evidence: 43,112 candidates and 41,883
local-screen passes, not model-audited v2 releases. Preserved existing files and
added exact parent retention/import with provenance and no inherited approval.
See [v2 implementation and limits](pages/coverage-v2.md). Language evidence
expansion, source expansion, restored model audits and full-scale validation
remain unfinished. No new HF upload or live DFM replacement.

## 2026-10-02 — Language-specific linguistic expansion

Compiled separate expanded books for all 21 languages, with 8,327 additional
lexical spelling mappings, guarded case/mood/pronoun/article/word-order contexts,
and Greek/Estonian orthographic generators. Shared execution, separate language
evidence. Fixed whitespace-token licensing and English fallback precedence.
Rejected a mislabeled Nynorsk resource containing Sámi examples. Model audits
remain deferred; no new releases or uploads. See
[linguistic expansion](pages/linguistic-expansion-v2.md) for the per-language
overview, receipts, evidence limitations and source-yield validation run.

The uniform 21-language source pilot and targeted opportunity pilot both completed
without subprocess errors (76,794 and 69,061 candidate rows respectively,
including retained parents). Targeted grammar retrieval preserves source splits
and restricts held-out supplementation to fixed challenge documents. Added
Finnish quantity/gemination spelling with primary-study support, and refined
Romanian subjunctive licensing with independently checked noun-subject number.
Romanian remains thin, especially held out. Latest combined inventory is
`la_output/v2/linguistic-expansion-v5/inventory-expanded.json`; 235 automatic tests
pass and six are skipped. These are implementation/yield results, not audited
linguistic quality or proof of final representativeness.

## 2026-10-02T09:54:57.612331+00:00 — Priority linguistic gaps implemented

Expanded Nynorsk lexical input from 2 to 21 dictionary-screened examples using
Nynorsk-labelled sections of a pinned learner study; Bokmål is a veto only.
Added Romanian object-relative marker omission and Ukrainian verb-governed
dative with explicit-subject safeguards, then independently sourced German
and Polish inputs for the shared engine. New coverage taxonomy is v2.3; the
50% clean-control requirement and old datasets are preserved.

Completed five-language source pilots plus a Nynorsk spelling pilot and German
perfect-clause refinement. New Romanian/Ukrainian/Polish grammar has support
in all inherited splits; German remains sparse and is not declared solved.
Nynorsk lexical pilot has 187/169/156 distinct source sentences and 14/11/13
distinct mappings. Automatic checks: 240 passed, six dependency skips.
Agent inspection is separately recorded and flags one questionable existing
Nynorsk source; no human linguistic validation, model audit or upload occurred.
See [implementation and remaining queue](pages/priority-language-gaps.md) and
[verification](artifacts/linguistic-expansion-20261002/priority-gaps/verification.json).

## 2026-10-02 — All-language main-gap expansion

Expanded all 21 language inputs using the shared pipeline: noun-subject verb-person contexts for 15 inflecting languages; English possessives, Dutch d/t noun/pronoun contexts, French homophones/elision, Nordic obligatory word boundaries, further case government, Greek explicit paradigms, Romanian non-diacritic evidence, and Estonian unanimous Tartu L2 lexical corrections. Excluded unsafe Danish v2 rules; legacy inputs and old pairs remain preserved. Two complete all-language corpus passes plus targeted follow-ups yield 386,699 distinct unaudited candidates. Every language has at least five grammar families and four spelling mechanisms with at least five distinct source sentences in each inherited split; rare secondary families remain explicitly reported. Final inputs are pinned in the v19 inventory. 257 tests pass, zero skipped; diff whitespace checks pass. No audit or upload. See [all-language implementation and measurements](pages/all-language-gap-closure.md).

## 2026-10-02T21:29:18.593607+00:00 — Sparse grammar families and sourced spelling

Expanded language-owned case government, adjective agreement, subordinate mood and verb-number inputs; fixed shared contraction offsets and finite/infinitive lexical vetoes. Finnish/Estonian/Greek/Nynorsk screened spelling additions are now 142/222/75/36. Pinned the mixed v26 inventory, preserved old pairs and 50% clean controls, and retained superseded diagnostic files with explicit non-promotion warnings. Focused candidates cover every targeted family in all splits; depth remains limited for some rare families. 268 automatic tests passed, zero skipped. Agent inspection is separate from human validation; model audit remains deferred. See [evidence and limitations](pages/sparse-family-expansion.md).

## 2026-10-03T03:59:14.056577+00:00 — Government depth and known source/parser risks

Expanded German/Finnish/Estonian governors to 14/26/12, with new Finnish elative/illative and Estonian allative patterns. Added conservative Faroese predicative agreement and six attested Nynorsk spellings (42 total screened additions). Fixed reproduced source/subject risks, protected title-like adjective phrases, and pinned five known-risk source quarantines without deleting old records. Measured newly generated support excluding retained historical pairs and current exclusions. Shared sharded CPU generation preserves document/split assignments; initial absent-language launcher failures are explicitly reconciled. 273 tests passed; human validation absent and model auditing deferred. See [details](pages/government-depth-and-source-risks.md).

## 2026-10-03 — Additional-only v2 release contract

User chose new pairs only, prioritizing previously unused originals before
reusing v1 originals. Recorded cross-release clean-control uniqueness and kept
50% clean controls: selection must decouple controls from corruption pairs and
report insufficient unique-control capacity rather than repeat controls. Actual
published-v1 indexes and generation/selection/export enforcement remain to be
implemented; current pilots are not compliant release artifacts. Documentation
change only, no linguistic validation, generation, audit or upload. See
[release contract](pages/coverage-v2.md).

## 2026-10-03 — Clean-control shortage must not cap v2 pairs

User clarified that 50% clean controls is a target, not a hard minimum. If unused
clean sentences are exhausted, continue generating qualifying additional pairs,
never duplicate clean controls, and report actual clean fractions per language,
task and split. This supersedes the preceding strict-ratio size limitation.
Runtime policy, selection/export and validation still need the additional-only
implementation; this entry records the decision, not completed enforcement.

## 2026-10-03 — Additional-only v2 implementation and CPU launch

Implemented normalized immutable published-v1 indexes, fresh-first CPU generation
with deferred historical originals, shared isolated/composed checks, independent
unique clean-control pools, checker retry preservation, repeated-original
selection and variable-clean-ratio export validation. Added document-backed
Danish sources and explicit generator-only grammar-screening evidence pending
GPU audit. Separate user-requested agents delivered Latvian and Lithuanian
inputs/source pilots: Latvian38 and Lithuanian10 observed spelling mappings,
11 grammar rules/9 families plus3 spelling generators each. Both share the
generic pipeline. Launched23 languages with6 workers each (138 maximum);
285 automatic tests passed, zero skipped. No human validation, GPU audit or
upload. See [campaign/evidence](pages/additional-v2-production.md).

## 2026-10-03T05:47:39.407789+00:00 — Baltic production paused for main-gap expansion

Per user instruction, stopped only Latvian and Lithuanian process trees while
preserving their candidate databases and checkpoints. Other21 languages continue.
Separate language agents are improving case government, observed/productive
spelling and source support for finite agreement before new versioned Baltic
inputs are launched. No old resources or candidates were deleted.

## 2026-10-03 — Slow-language CPU expansion and revised Baltic launch

Allocated128 additional workers across ro/nl/pt-PT/is/da/en/el; preserved checkpoints and measured before/after throughput. Six show sustained gains; Dutch remains limited by slow ordered batches. Revised LV/LT inputs launched separately with6 workers each after corpus diagnostics and294 passing automatic tests. Original Baltic outputs preserved; no GPU audit. [Allocation and measurements](pages/additional-v2-production.md#cpu-allocation-and-measured-scaling-2026-10-03).

## 2026-10-03 — Dutch scheduler and JVM overhead repair

Replaced ordered batch barriers with a bounded completion queue. Inspected JVM thread dump:111 GC/G1 threads consumed most sampled CPU. Resumed only Dutch with34 workers, a4GiB serial-GC JVM limited tooneCPU, and all20,844 checkpointed candidates preserved. Strict runner-only identity migration recorded; linguistic code and checking retained.297 automatic tests passed; identical sampled checker matches, but no per-request latency improvement demonstrated. [Diagnosis and measurements](pages/additional-v2-production.md#dutch-throughput-repair-2026-10-03).

## 2026-10-03 — Bottlenecks beyond Dutch inspected

Confirmed remaining old batch scheduling, oversized Java thread pools with lower sampled GC cost than Dutch, and significant Bokmål/Faroese quota/split bottlenecks. Recorded measurements and limitations; no restarts or resource changes. [Evidence](pages/additional-v2-production.md#other-language-bottleneck-inspection-2026-10-03).

## 2026-10-03T08:05:37.443692+00:00 — All-language scheduling and missing-family repair

Rolled the bounded scheduler and constrained JVMs to all23 languages, preserved checkpoints, prioritized Faroese training sources and added family diagnostics. Repaired phrase-level lexical screening and explicitly recorded selected English/Dutch generator-only admissions pending GPU audit. Targeted Czech source retrieval and English guarded deletion supplement restore additional families.304 automatic tests passed. No GPU audit/human validation/upload. [Details and evidence](pages/campaign-throughput-and-family-repair.md).

## 2026-10-03T08:12:16.067349+00:00 — Faroese growth authorized; final sparse-family retrievals

Raised Faroese’s exploratory target from88,233 to478,930 pairs while retaining training priority and quality/identity requirements. Retrieved fresh real-source Bokmål negation-order and Icelandic government examples; queued exact source chunks in versioned restarts without weakening guards. [Evidence](pages/campaign-throughput-and-family-repair.md).

## 2026-10-03T08:22:33.328901+00:00 — Missing-family recovery confirmed; Bokmål test priority

All13 former language/family zeroes now have CPU-screened candidates; breadth remains a separate requirement. Bokmål test-first traversal cut its volume deficit from30,654 to about6k in under5minutes. Faroese retains its expanded target and training priority; duplicate resource loading is removed in its pinned v6 runtime.306 automatic tests passed. [Evidence](pages/campaign-throughput-and-family-repair.md).

## 2026-10-03T08:42:05.373640+00:00 — Additional64 CPU workers

Rescaled Faroese, French, Ukrainian, Dutch, Czech and Romanian, bringing the configured total to330 workers. Existing checkpoints, runtime/input identities and priorities were preserved; all six identities checked automatically. JVM limits remain unchanged. [Allocation and measurement evidence](pages/campaign-throughput-and-family-repair.md#additional-cpu-allocation).

## 2026-10-03T09:01:09.421686+00:00 — English transport repair and CPU reservation

Measured a local checker keep-alive delay and deployed connection-close transport to English with exact identity migration;16 full response comparisons matched and36 relevant tests passed. Portuguese generation is finished and serial audit export continues. Released its30-worker allocation and added18 workers across Dutch/French/Ukrainian/Italian for318 active generation workers. Enforced320-logical-CPU affinity across DaLA, reserving64 logical CPUs on32 physical cores. [Evidence](pages/campaign-throughput-and-family-repair.md#english-transport-repair-and-reserved-cpu-capacity).

## 2026-10-03T09:06:45.735282+00:00 — English transport follow-up verified

Production exposed stale pooled sockets after header-only close requests. Explicit connection-pool closure removed probe failures (0/80 versus20/80); final client responses matched16/16 reference comparisons. English now measured17.77/18 CPU equivalents after warmup. All other resource allocations and the64-logical-CPU reservation remain in place. [Details](pages/campaign-throughput-and-family-repair.md#english-transport-repair-and-reserved-cpu-capacity).

## 2026-10-03T09:37:52.386518+00:00 — Enforce coverage-only candidates

Replaced scarcity-only ranking in filled scopes with hard family eligibility before composition and checking. Skip completed scopes and irrelevant source checks/control production; refresh committed coverage state in workers and checker retries.43 automatic tests passed. Deploying exact per-language runtime migrations with checkpoints and CPU affinity preserved. [Implementation and evidence](pages/campaign-throughput-and-family-repair.md#strict-coverage-only-generation).

Coverage-only rollout completed for all21 still-generating languages. Exact identities and startup health checked; live inspection found only requested deficient families generated for Finnish/Bokmål/Latvian/Spanish, and all26 new retained pairs passed per-scope family eligibility inspection. Finished Faroese preserved and its22-worker allocation released.

## 2026-10-03T09:44:39.525894+00:00 — Reallocate up to320 client workers

Released Finnish's6-worker allocation after generation finished (serial export continues). Used30 available slots for Dutch+16, English+8 and Romanian+6, bringing assigned client workers to320. Kept the320-logical-CPU affinity constraint,64 reserved logical CPUs, coverage-only filtering and all checkpoints. [Allocation and evidence](pages/campaign-throughput-and-family-repair.md#reallocation-up-to-the-client-worker-limit).

## 2026-10-03T10:21:12.839365+00:00 — Resolve identified coverage stalls

Recovered15 of20 listed stalled family/split cells using targeted, unchanged source paragraphs and removal of Bokmål's test-first bias. Waived five Catalan doubling floors because they demand heavy repetition of one lexical item; actual counts remain unchanged. Added identity-pinned, validated waiver support and explicit status accounting.44 automatic tests passed; no GPU/human validation. [Decisions and evidence](pages/stalled-coverage-resolution.md).

- 2026-10-03T10:53:39.592767+00:00: Reviewed 91 new stalled family/split cells; targeted same-source paragraphs and identity-pinned explicit waivers preserve raw counts and checker requirements. Reassigned 52 released Romanian/Estonian clients within the 320-worker cap. See [stalled coverage resolution](pages/stalled-coverage-resolution.md) and its second-review evidence. Operational checks and agent assessment only; GPU audit remains pending.

  Second-review result: 32 recovered / 59 waived among 91 stalled cells, plus two uneconomic training spelling floors waived. No active zero-progress coverage cell remains in the observation window; slow nonzero tails remain required.

- 2026-10-03T11:12:07.880591+00:00: Applied user-authorized six-hour coverage-tail cutoff: 49 explicit additional per-split waivers, unchanged observed counts and quality guards. Reassigned 31 released clients from Spanish/Latvian/Polish/Lithuanian to Danish/Dutch/Icelandic/French; retained 320-client cap. Automatic identity/count/affinity checks passed; no GPU audit or human validation. See [coverage resolution](pages/stalled-coverage-resolution.md).

- 2026-10-03T11:22:42.445421+00:00: Measured a complete five-minute coverage window as explicitly requested; waived 59 cells with zero progress or >6h projections without altering observed counts or quality guards. Reassigned 41 released Bokmål/Nynorsk/Catalan/Italian workers to German/Swedish/French/Dutch within 320. Volume shortfalls retained; short-window nonfinite ETAs reported honestly. See [coverage resolution](pages/stalled-coverage-resolution.md).

  Swedish subsequently entered export with volume quotas filled; reassigned another 14 clients to Dutch/German (55 slots redistributed total, 320 assigned). Latest 264.9-core sample precedes those final two restarts.

- 2026-10-03T11:36:19.318538+00:00: Reviewed last 15.4 minutes of actual coverage progress; waived one Dutch training demonstrative-agreement floor (475/1000, +20, 6.75h projection), preserving counts/quality. All 320 slots occupied; no released pool to redistribute. Volume/coverage ETAs kept distinct. See [coverage resolution](pages/stalled-coverage-resolution.md).

  German/French subsequently fulfilled effective requirements; Greek exhausted source traversal with one 87/100 spelling cell. Reassigned their 78 released workers to Dutch/Danish/Icelandic/English, remaining at 320 assigned and preserving exporters.

- 2026-10-03T11:58:28.546660+00:00: Began all eleven fourth-wave DaLA v2 inputs through shared compiler/checker code. Added fail-closed coverage admission, corpus probes, external dictionary inputs, Serbian Latin resource correction and opt-in caseless Persian source filtering. 21 automatic tests passed. No new language admitted yet; native grammar/spelling gaps remain. Reserved Czech’s 12 released slots for preparation. See [fourth-wave DaLA](pages/fourth-wave-dala.md).

- 2026-10-03: Continued all-34-language CPU objective; parameterized existing lexical expansion, added explicit source-notation and Persian annotation defaults, 30 automatic checks passed. Started immutable lexical coverage probes; added rolling per-cell monitoring and reassigned finished Icelandic workers. See [fourth-wave DaLA](pages/fourth-wave-dala.md).

- 2026-10-03: Added Hungarian native object/possessor constraints and sourced Slovenian/Persian spelling reviews; 75 regression checks passed. Started nine canonical Wikipedia coverage probes. Danish joined English/Icelandic in CPU export; redistributed its clients within the fixed 320 budget. See [wave4 evidence](pages/fourth-wave-dala.md).

- 2026-10-03: Continued 34-language CPU goal; recovered exact isolated legacy policies after refused nl/uk restarts; added first-release empty exclusion indices with v1-bypass guards, HU52/SK49 sourced spelling, Persian native morphology alignment, explicit attested-only assembler mode, guarded Bulgarian relative agreement, and pinned Slovak lexical evidence. Fourth-wave admission still pending; automatic checks and agent inspection are not human validation. See [fourth-wave DaLA](pages/fourth-wave-dala.md).

- 2026-10-03: Continued 34-language CPU campaign; froze six candidate probe runtimes, repaired Croatian/Serbian auxiliary subparadigm mixing, documented measured Slovenian/Croatian/Hungarian coverage and remaining wave4 blockers. Added provenance-preserving Serbian script rendering and closed-paradigm completeness checks. Automatic tests and agent inspection remain distinct from native validation; no new admission or GPU audit claimed.

- 2026-10-03: Ukrainian CPU generation completed and export started; redistributed its 44 workers to Dutch (308 + 12 preparation). Added 49 sourced Serbian spelling mappings and Persian guarded direct-object-marker corruption; started provenance-preserving Serbian script pilot and queued automatic negative guards.

- 2026-10-03: Negative native-example probes found/fixed a shared syncretic nominal replacement bypass; refreshed admission measurements required. Added exact-deduplicated sharded probes, five meaningful Persian grammar families, 10k-document Persian/Serbian pools, and CC0 LOD conversion yielding 38,819 native analyses. 66 focused automatic tests passed; no new-language production admission yet.

2026-10-03: Continued all-34 CPU goal. Dutch308 (~285 core equivalents), ten frozen admission probe clients plus bounded safety/Albanian preparation within320. Added textless morphology opt-in, native Albanian noun/demonstrative inputs and guarded linking-article operator; 53 linguistic tests and textless regression passed. Recorded measured HR/SK breadth and source-quality/collective-agreement findings; no automatic linguistic-validation claim.

2026-10-03: Croatian CPU admitted and production started (64workers,165419 source documents), known bad originals explicitly excluded. Dutch244 recovered from checker startup collision with exact identity migration and per-port locks;12 checker tests passed. Slovenian safety-harness ambiguity corrected,31 probes pass; old failure retained.

2026-10-03: Diagnosed Hungarian valid-word spelling candidates, added native-morphology spelling veto and checksum-pinned native Hunspell backend, launched six-language admission-v3 remeasurement. Persian live diagnostics exposed SPACE-child and marker-POS mismatches; corrected guards/data and constrained written imperfective joiners, pending new bundle and coverage.

- 2026-10-03: Continued wave4 admission: Persian v23 and Albanian v24 expanded live measurements; 57 Albanian curated nonword mappings; postverbal object guard test; Serbian script safety cases; Dutch/Croatian production monitoring. See [fourth-wave DaLA](pages/fourth-wave-dala.md).

- 2026-10-03: Started full-source Slovenian CPU production at32 clients; reduced Croatian to32, kept Dutch244. Added31 screened Belarusian curated spellings and native safety cases; Slovak collective-head exclusion and56 passing linguistic tests; diagnosed remaining Persian mood/object sparsity and prepared targeted-source retrieval.

- 2026-10-03T16:31:57.746962+00:00 — Wave4: HU/SK admitted and launched16 clients each; BG/BE admitted after native samples/negative checks; SQ parser adjective guard tightened with native POS attestations; FA mood and SR spelling support still below admission floors. Bosnian Apertium conversion and3 tests complete;61 combined checks pass. No GPU audit or native human validation.

- 2026-10-03T16:45:09.451597+00:00 — BG/BE production launched8 clients each; SL reduced16; exact-source HU/SK spelling-tail replay started. Bosnian54 native textbook spelling mappings screened; syntax admission still pending. All data remain CPU candidates.

- 2026-10-03T17:05:29.303227+00:00 — Continued all34 CPU campaign: source-targeted SL/BG/BE tail recovery; HU optional spelling-tail resolutions after exhaustive replay; SQ v30 remeasurement; SR nine grammar/five spelling support and34 negative probes. Diagnosed LB native XML optional subtype omission, revised recipe; bounded parser remains diagnostic.

- 2026-10-03T17:31:26.554848+00:00 — Slovenian CPU-complete958764 candidates, four documented optional spelling-tail shortfalls; Serbian admitted and launched16 workers from SL. All34 objective remains active,24 CPU-complete. SQv32 context extension tested; BS/LB syntax diagnostics still too sparse and unadmitted.

- 2026-10-03T17:41:48.022375+00:00 — Dutch generation pool filled,244 workers released and rebalanced to SR/BG/BE/HU/SK;304production+16preparation cap. SQv5 eight-client remeasurement after capitalized-source retrieval fix. LB independent-feature syncretism guard added with regression test;72 focused checks passed.

- 2026-10-03: Continued all34-language CPU campaign; NL and HU finalized, BG
  finalizing. Added explicit diagnostic native bounded-parser integration and
  pinned LB/BS source preparations; live coverage probes remain unadmitted pending
  breadth/reference evidence.72 focused automatic tests pass. See fourth-wave page.

- 2026-10-03:29/34 CPU languages complete; BE secondary spelling tails closed
  after two source replays. SR192 continues; four languages remain in preparation.
  Persian active/passive lemma contamination caught during inspection and repaired
  before admission. Expanded LB conditional orthography/native contexts and BS
  bounded diagnostics; retained all failed/superseded evidence and documented limits.

- 2026-10-03: Completed Bosnian and Albanian expanded live breadth probes;
  documented native textbook-reference annotation limits and source quarantines.
  Added native Luxembourgish dative article government, started24-client admission
  measurement, and passed23 focused checks. Serbian restarted128 clients with
  4,018 lexically-screened spelling opportunities; optional lexical_other tail
  resolution preserved with evidence. All work remains CPU preparation/generation.
- 2026-10-03: Bosnian admitted and production launched48 clients. Albanian fifth
  form gate remains strict; native documented genitive readings added and fresh
 24-client probe started. Luxembourgish passes numerical breadth but final agent
  review found apostrophe spacing risk; fixed all DET targets and restarted32-client
  measurement. Serbian test-tail opportunity exhaustion recorded explicitly.
- 2026-10-03: Diagnosed BS shared-filesystem SQLite reader locks (109pairs/s,
  3.1cores/48workers). Added local verified prior copy and per-sentence atomic
  coverage notifications; durable state remains SQLite.17 focused tests passed;
  restarted same48-worker BS workload to measure the operational change.
- 2026-10-03: BS full-source CPU pass ended70,619 candidates; preserved unresolved
  actual split floors in source-exhaustion.json. FA/LB admitted and launched;
  FA increased192workers using released BS capacity.31/34 CPU-complete, with
  source-limited outcomes explicitly separated from target-sized completion.
- 2026-10-03: All34 language inputs now admitted/completed; SQ192+FA128 use320
  clients. FA's latest sample2,881pairs/s/125.3cores after cache/read-path changes.
  Added native-provenanced targeted grammar retrieval with strict identity/marker
  tests to prepare coverage-tail recovery. No GPU audit or upload.
- 2026-10-03: Closed all 34 CPU outputs after full traversal of exported pair,
  control and pending streams: 29,825,111 candidate pairs and 5,386,200 controls;
  no within-language duplicate controls or pending checker rows. All 11 wave-four
  packs passed frozen admission with empty prior-release indexes. Recorded actual
  family/split shortfalls, BS/LB/SQ source exhaustion, FA production-tail exceptions,
  and necessary balanced-size ceilings in pages/v2-cpu-completion.md and its JSON
  artifact. Candidate supply does not guarantee target-sized balanced releases.
  LV/LT export verification used their configured Baltic output paths after an
  initial verification script assumed the standard output folder; both passed.
  GPU audit, accepted selection and upload remain pending; no human linguistic
  validation is claimed. Generation allocation is zero.
- 2026-10-03: Reopened Dutch/Persian after user request to repair realized grammar
  coverage. Implemented reviewed-rule checker abstention handling for Dutch,
  nominal agreement and stricter relative licensing; Persian perfect participles,
  demonstrative-object marking, modal mood and native finite-tag repair. Preserved
  existing pools; prepared combined v1/v2 exclusion indexes and per-family-only
  recovery goals. 38 tests and 16 real-parser probes passed. Started 128 clients
  per language in frozen grammar-recovery-runtime-v1; audit remains pending.
  Evidence and limits: pages/dutch-persian-grammar-recovery.md.
- 2026-10-03: Persian v7 extends to seven corpus-observed grammar families,
  adding present-perfect and formal-future contexts; 12 parser probes passed.
  Full auxiliary opportunity retrieval queued 258,779 exact source paragraphs.
  Pure-category accounting tightened the old Persian pre-audit size ceiling to
  44,032; raised targeted grammar supply budgets accordingly. Recovery runs use
  128 Dutch + 190 Persian clients, reserving two workers for all-language category
  accounting. Added read-only stall reporting and completion-triggered worker
  transfer/export verification. The other 32 pools remain candidate-audit-ready.

- 2026-10-04: Recorded final Dutch/Persian supplemental exports and all-34 auditable
  pool manifest: 30,021,970 candidate pairs + 5,548,818 controls. Generation workers
  released; GPU audit pending. Preserved explicit unmet family targets and separate
  original pools. Counts are CPU candidates, not linguistic certification.
- 2026-10-04: Commit preparation updated six older test fixtures to provide the
  lexical-attestation set and replacement surface required by current guards; no
  production guard was relaxed. Full tests directory: 412 passed, 9 subtests
  passed. Staged whitespace check passed. Generated corpora/runtime outputs remain
  ignored; source, language inputs, tests, and durable wiki evidence are tracked.
