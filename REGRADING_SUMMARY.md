# Regrading evidence summary

CSCE 585 · Devon Goshorn and Phillip Minghao Li · Review dated 2026-12-17

Original evaluation **41/60**. Experimental rigor 10/20, result analysis 13/15, limitations 5/5, report quality 9/10, presentation 4/10.

## Response to feedback

| Instructor's criticism | Original submission status | Supporting evidence | Corrective action | New experimental findings | Remaining limitations | Relevant file paths |
|---|---|---|---|---|---|---|
| Repository lacked reproducibility instructions | A 122-byte README, inherited setup files, training code and online runner existed. End-to-end instructions and tracked RGB-D TUM configs were missing | Final Git tree, legacy environment files, missing YAML dependencies | Added setup, data, checkpoint, and result instructions. Restored omitted calibration and base YAMLs. Added candidate dependency pins and explicit error reporting | All required YAMLs resolve under the repository's loader. CPU checks reproduced published arithmetic. No new CUDA result | Original software lock, dataset hashes, exact job revisions and several raw outputs remain unavailable. GPU install/run awaits validation | [README.md](README.md), [AUDIT.md](docs/regrading/AUDIT.md) |
| Online evaluation used one sequence and seed with no uncertainty | Table III has one `fr1_desk` trial per mode and cap. `fr3_office` was an offline holdout and a qualitative example. Historical benchmark generated child did not apply the CLI seed | Original Table III, runner source, report limitations | Explicit parent/child seeds, fixed shared evaluation IDs, independent run directories, and paired summaries with SD and small-sample t intervals | Attempted two-arm setup smoke. The process failed importing PyTorch before running SLAM. Earlier separate Replica LGR was independently re-scored on CPU | No new TUM trial completed. The existing Replica evidence cannot substitute for TUM online repeats | [paired runner](scripts/regrading_online.py), [VALIDATION.md](docs/regrading/VALIDATION.md), [Replica output](docs/regrading/replica_visibility_recheck.json) |
| Infrastructure changes confounded contribution of learned pruning | System engineering was documented in Section III, but the named upstream job had different camera cleanup, IPC and pruning/maintenance behavior | Original report and source path audit; historical comparator is a repaired fork | Recorded source comparison and added within-fork reference and transport-only switch. Primary deployment contrast keeps the same integrated controller | At 1 GiB, arithmetic confirms 27.73–27.89% lower reported maximum process allocated peak for the revised bundle. Ranker was inactive there | No independent transport effect or strict upstream run has been measured. Transport-only mode remains GPU-unverified | [AUDIT.md](docs/regrading/AUDIT.md), [REPORT_ADDENDUM.md](docs/regrading/REPORT_ADDENDUM.md), [computed results](docs/regrading/table_iii_differences.json) |
| Offline gains did not establish online superiority | Table II reports 0.5404 versus 0.4165 rank correlation and 35.0% versus 23.5% bottom-20 recall. Table III reports mixed learned-minus-linear effects | Original PDF, archived student validation metadata, Table III arithmetic | Wrote a same-row held-out scorer and specified paired online conditions. Clarified label and budget scope | 0.25 GiB PSNR +0.16 dB and LPIPS −0.010. 0.5 GiB PSNR −0.56 dB and LPIPS +0.003. ATE deltas 0.3–0.4 mm in opposite directions. These are newly computed differences from old data | No original teacher predictions, repeated TUM results or uncertainty to establish significance | [held-out scorer](regrading_offline.py), [original PDF](final_report/main.pdf), [REPORT_ADDENDUM.md](docs/regrading/REPORT_ADDENDUM.md) |
| Presentation obscured question, contribution and findings | Question appears on slide 12. Several preceding or subsequent slides emphasize derivations or implementation. Results are on slides 21–28 | Original 30-slide deck including slide text, charts and embedded narration | Produced a concise slide deck source with results up front and technical details in an appendix | No new presentation was part of the graded submission | Revised source is available for a short walkthrough if the instructor permits | [PRESENTATION.md](docs/regrading/PRESENTATION.md) |

## Evidence dates and attribution

- **Originally submitted.** Taylor snapshot collection and training code, Ridge and distilled student paths, controller/IPC/memory engineering, final report and deck, and reported TUM and held-out snapshot observations.
- **Pre-deadline related research, outside the final comparison.** Git history preserves completed October opacity pilots on `fr1_desk` and `fr2_xyz`. Earlier Replica LGR and fixed-GT probe work also exists in a divergent local branch. Neither archive gives a matched December MLP/linear replication.
- **New documentation and analysis.** README, restored source-derived configurations, rubric/source audit, exact transcriptions of Tables II–III, report addendum, revised talk, and arithmetic on original results.
- **New execution.** CPU rerun of preserved earlier Replica checkpoint and archive. The paired TUM smoke attempt stopped at the dependency preflight. The archived original student checkpoint was inspected and its metadata matched the report. No new CUDA measurements are included.
- **New implementation.** Config and seed plumbing, fixed-ID evaluation, matched trial manifest/aggregator, within-fork transport-only comparison, and matched-row offline scorer.

## Concise reconsideration note

Hi Professor Jamshidi,

Thank you for the feedback on our final project. We agree that the submitted checkout lacked the setup and reproduction steps needed to verify the results, and that our online study covered one sequence with one trial per condition. We have added the missing instructions and configurations and documented which claims the original results support.

One result we would appreciate your reconsidering under experimental rigor and result analysis is the original system comparison. On TUM `fr1_desk`, both revised systems completed the 0.25 and 0.5 GiB conditions where our reported baseline ran out of memory. At 1 GiB, the revised systems showed about 28% lower maximum per-process allocated GPU memory and about 1 dB higher PSNR, with lower throughput. These measurements reflect the combined system changes. Our distilled model ranked held-out Taylor targets better than Ridge, while the online results showed no consistent advantage over the fitted linear score.

Would you be willing to review the evidence summary and reconsider any portion of the original assessment that these documented findings support? We have labeled all post-submission work separately and would also be glad to give a short walkthrough if helpful.

Best,
Phillip Minghao Li
