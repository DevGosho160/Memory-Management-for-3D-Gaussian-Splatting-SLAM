---
marp: true
theme: default
paginate: true
title: Gaussian retention under a memory budget
---

# Gaussian retention under a memory budget

**Can a learned scorer improve MonoGS when the memory controller stays the same?**

Devon Goshorn and Phillip Minghao Li · CSCE 585

The student improved offline ranking. Both integrated systems completed the low-budget run. Online rendering favored different scorers at different budgets.

<!-- 25 seconds. Lead with the question and the two findings. -->

---

## Why prune an online map?

- New observations and densification add Gaussians.
- The same map supports tracking and rendering.
- Deletion makes room for new observations and can remove useful detail.

**Two decisions:** how much memory to reclaim and which Gaussians to keep.

<!-- 30 seconds. A Gaussian is one colored 3D primitive. -->

---

## The policy comparison changes the second-stage scorer

1. Estimate map occupancy at a keyframe.
2. If over the limit, prune low-opacity points first.
3. If pressure remains, score survivors and remove low-ranked points.

| Fitted linear | Distilled MLP |
|---|---|
| Seven feature signals | The same seven signals plus three state inputs |
| Weighted sum | Two hidden layers learned from a Taylor-supervised teacher |

Both share the controller and the first-stage opacity rule.

<!-- 40 seconds. Describe the controller and classifier at this level. The appendix has the details. -->

---

## The student ranked the offline proxy better

Held-out TUM `fr3_office`, 118 snapshots

| Metric | Ridge | Distilled MLP |
|---|---:|---:|
| Spearman correlation | 0.4165 | **0.5404** |
| Bottom-20% recall | 23.5% | **35.0%** |
| Top-20% preservation | 96.0% | **98.4%** |

The target is local loss sensitivity to individual opacity changes.

<!-- 45 seconds. The proxy rewards agreement with current-window loss sensitivity. The online experiment measures tracking and rendering after real deletions. -->

---

## Rendering results changed direction with the budget

Original TUM `fr1_desk` sweep, one trial per cell, 592 frames

| Cap | Linear PSNR | MLP PSNR | MLP minus linear ATE |
|---|---:|---:|---:|
| 0.25 GiB | 19.20 dB | 19.36 dB | +0.3 mm |
| 0.50 GiB | 19.77 dB | 19.21 dB | −0.4 mm |
| 1.00 GiB | 19.73 dB | 19.76 dB | 0.0 mm |

The second-stage ranker did not trigger at 1.00 GiB. Each active comparison is one recorded run on one sequence.

<!-- 45 seconds. Point out the sign change and small magnitude of the ATE deltas. -->

---

## The combined system used less process-allocated memory

At 1.00 GiB, the original run reported:

| Metric | Reported baseline | Linear | MLP |
|---|---:|---:|---:|
| Maximum process allocated peak | 558.7 MiB | 403.8 MiB | 402.9 MiB |
| Final Gaussians | 27,443 | 191,028 | 193,960 |
| Online throughput | 0.38 FPS | 0.26 FPS | 0.26 FPS |

Both revised modes completed the two lower caps. The reported baseline ran out of memory at both. The modes also differ in scheduling/transport and maintenance.

<!-- 45 seconds. Explain that a CUDA allocator peak excludes other processes and allocations. Larger final maps accompanied lower FPS. The data do not isolate rasterizer time. -->

---

## The online scorer advantage remains unestablished

- The original evidence supports better Taylor ranking and a measurable **system-bundle** result.
- A fair follow-up pairs policies by scene, seed, transport, and budget and fixes view/trajectory IDs.
- Same-revision arms compare reference, transport optimizations, linear pruning, and MLP pruning.

**Status:** runner and setup repairs are post-submission. TUM repeats are pending a working CUDA environment.

<!-- 35 seconds. Use the paired experiment to explain which claims would change with more evidence. -->

---

## Appendix · Controller accounting

- SH-0 parameters occupy approximately 56 bytes per Gaussian.
- The map estimator models approximately 224 bytes with gradients and Adam moments.
- Nominal 0.25/0.50/1.00 GiB settings map to 17.88/31.20/82.40 MiB high watermarks.
- When the predicted footprint crosses the limit, the controller attempts to prune toward 85% occupancy.
- Application memory also includes contexts, simultaneous processes, caches and renderer buffers.

---

## Appendix · Teacher, student and comparison details

- The Taylor target uses the absolute product of opacity and its mapping-loss derivative, aggregated inside the active keyframe window.
- The teacher tokenizes ten inputs and uses two attention layers. The 10→64→64→1 MLP distills a blend of teacher predictions and Taylor labels.
- Historical ATE uses SE(3)-aligned keyframes. Rendering uses every fifth non-keyframe. The new protocol uses common IDs.
- An upstream/fork comparison changes multiple blocks. Transport-only versus reference isolates a transport bundle. MLP versus linear isolates the deployed scorer, including context.

---

## Appendix · Sources

- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
- Matsuki et al., *Gaussian Splatting SLAM*, CVPR 2024.
- Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012.
- Original course report, Tables II–III and Sections III–VI.
