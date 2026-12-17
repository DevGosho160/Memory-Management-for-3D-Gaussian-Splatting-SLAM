# Technical report addendum

## Question and hypotheses

Continuous keyframe growth creates memory pressure in MonoGS. We test whether an offline opacity-sensitivity proxy can support smarter Gaussian retention at runtime. The systems contribution integrates a map-footprint controller and process-memory changes. The ML contribution tests a fitted seven-feature linear score against a distilled nonlinear score with three additional state inputs. The teacher and student are evaluated against the proxy in held-out snapshots. The online test asks whether better proxy ranking translates into a better quality/memory/runtime trade-off when the runtime controller is shared.

H1 predicts better within-snapshot ranking by the nonlinear student. H2 predicts better held-out-view quality or tracking at a matched budget, with comparable completion and throughput. H3 predicts that camera/IPC changes reduce allocator pressure independently of the scoring model. The original online design addresses H2 descriptively and observes a bundle relevant to H3.

## What the original measurements show

### Offline

Table II reports 118 held-out `fr3_office` snapshots. Spearman is 0.5404 for the student versus 0.4165 for Ridge. Bottom-quintile recall rises from 23.5% to 35.0%. Top-quintile preservation rises from 96.0% to 98.4%. The exact student metadata matches the reported student numbers. This supports alignment with a local, first-order opacity objective. It does not establish future tracking utility, favorable group removals, or a held-out online advantage. Offline memory-fullness features also represent a different quantity from live map-budget occupancy.

### Online, MLP minus fitted linear score

Original Table III reports one `fr1_desk` trial per cell, 592 frames, seed labeled 0, on an RTX 5060 Ti. Deltas below are descriptive arithmetic from rounded report entries.

| Nominal cap | ATE Δ, mm | PSNR Δ, dB | SSIM Δ | LPIPS Δ | Peak allocated Δ, MiB | Final Gaussian Δ | FPS, both |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.25 GiB | +0.3 | +0.16 | +0.004 | −0.010 | +5.5 | +344 | 0.31 |
| 0.50 GiB | −0.4 | −0.56 | −0.004 | +0.003 | −15.0 | −652 | 0.27 |
| 1.00 GiB | 0.0 | +0.03 | −0.001 | +0.002 | −0.9 | +2,932 | 0.26 |

Rendering differences reverse by cap. The 0.3–0.4 mm ATE differences sit around 14–16 mm absolute trajectory error. Without run-to-run variability and matched pose IDs, their practical significance remains undemonstrated. Equal rounded FPS retains a resolution of 0.01 FPS. At 1 GiB the report identifies zero second-stage ranker calls, so that cell cannot test a ranker effect.

### Online, revised bundle versus reported baseline

At 1 GiB, revised policies have roughly seven times the baseline's **final** Gaussian count, 1.00–1.03 dB higher PSNR, 0.054–0.056 lower LPIPS, and 27.73–27.89% lower maximum process PyTorch allocated peak. Rounded FPS drops from 0.38 to 0.26 (31.58%), while ATE increases by 0.4 mm. At 0.25 and 0.5 GiB the revised arms finish and the report baseline hits frontend OOM. This is a system-bundle observation, conditional on the single run at each cap and cross-revision provenance. Larger maps and lower FPS co-occur; timing also includes camera scheduling, map optimization, queue behavior and rendering complexity. Final Gaussian count cannot measure per-frame rasterization cost or prove causality. A controlled replay with equal camera sets, measured visible splats and phase timing would test that explanation.

The reported counts do support the shared opacity filter removing a majority of threshold-driven evictions at both active budgets. Using the explicit stage counts in Section V-C, the share is 55.04% and 60.20% at 0.25 GiB, and 67.57% and 68.71% at 0.50 GiB for linear and MLP respectively. The text's 68–75% range does not match those four numerator/denominator pairs. Stale-opacity and densification deletions are excluded from this calculation.

## Recovered October TUM pilots

The Git object at `12d6b91` records older 1 GiB opacity runs for `fr1_desk` (592 frames, 14.83 mm ATE, 0.404 FPS) and `fr2_xyz` (3,397 frames, 12.38 mm ATE, 1.610 FPS). These were completed preliminary runs on two sequences. They used earlier code and policy choices and lack a comparable trained-MLP arm. The `fr3_office` pilot preserves intermediate telemetry with no final online summary. [Recovered source values and blob hashes](october_tum_archive.json).

## Additional evidence from the earlier research branch

A new CPU inference check on the preserved Replica Room 0 visibility archive independently reproduced No-Neighbor LGR AP **0.986722** versus Recency **0.984938** over 1,287,265 rows in 34 states. The mean per-state paired delta was +0.000964 (SD 0.002867, 21 of 34 positive). These states are correlated from a single sequence. The stored raw output describes the spread and does not assign an independent-scene confidence interval. This evidence uses a different checkpoint and label from the submitted Taylor/FT pipeline.

The pre-existing separate Replica V2 diagnostic has 42 fixed-GT mapping records (seven arms, two held-out scenes, three seeds), all at a maximum 38,000 active rows. Its selected hybrid had no supported probe translation advantage over Random and lost final reconstruction quality on Room 1. Those fit results are probe registrations with known mapping poses. They cannot replace a repeated, end-to-end TUM trajectory evaluation.

## Decision and limitations

The strongest original systems result is lower **measured maximum process allocation** and low-budget completion while retaining render quality on one sequence. The offline label-ranking improvement is measurable. The current data support no reliable online superiority of the distilled MLP over the fitted linear comparator. The independent sizes of the transport, maintenance, and scoring effects await the matched ablation. Application-wide GPU memory and causal runtime attribution also remain open.

See [the original PDF](../../final_report/main.pdf), [computed comparison data](table_iii_differences.json), and [validation notes](VALIDATION.md).
