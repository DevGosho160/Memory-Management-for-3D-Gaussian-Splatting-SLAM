# Recovered experimental evidence

These tables summarize saved runs from the earlier project and Git history. Each row retains the scope of its source experiment.

## October TUM opacity pilots at nominal 1 GiB

| Sequence | Archived coverage | ATE RMSE (mm) | Online FPS | Frontend peak (MiB) | Backend peak (MiB) | Final Gaussians | Max observed Gaussians |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr1_desk | 592 completed | 14.83 | 0.404 | 529.0 | 481.0 | 29,214 | 36,493 |
| fr2_xyz | 3,397 completed | 12.38 | 1.610 | 443.3 | 598.5 | 29,491 | 34,922 |
| fr3_office | last frame index 799 (partial) | — | — | 380.6 | 537.3 | — | 36,692 |

The complete cases have both completion events and final ATE. The fr3 trace ends without a completion event or archived failure reason. Peaks are PyTorch allocated bytes per process. Rendering metrics were unavailable for these selected cases. The older fr1 density pilot records 15.46 mm ATE and 0.418 FPS on 592 frames.

[Archived online/ATE summaries](october_tum_archive.json) · [Full-trace summaries and Git blob IDs](october_tum_telemetry.json)

## Earlier online Replica pilots

### Office 0 slice

| Policy | Frames | Fixed-ID ATE (mm) | PSNR (dB) | SSIM | LPIPS | FPS* | Backend peak allocated (MiB) | Final Gaussians | Row cap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference | 100 | 0.788 | 42.51 | 0.9835 | 0.038 | 0.339 | 1096.4 | 55,977 | — |
| opacity | 100 | 0.906 | 40.96 | 0.9763 | 0.065 | 0.337 | 976.2 | 33,731 | 40000 |
| random | 100 | 0.881 | 41.27 | 0.9783 | 0.056 | 0.335 | 983.0 | 33,095 | 40000 |
| lru | 100 | 1.056 | 37.33 | 0.9641 | 0.117 | 0.379 | 963.7 | 30,910 | 40000 |
| tracking_support | 100 | 1.008 | 41.05 | 0.9781 | 0.059 | 0.398 | 945.1 | 32,476 | 40000 |

### Room 0 prefix

| Policy | Frames | Fixed-ID ATE (mm) | PSNR (dB) | SSIM | LPIPS | FPS* | Backend peak allocated (MiB) | Final Gaussians | Row cap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference | 100 | 1.163 | 36.78 | 0.9645 | 0.084 | 0.412 | 1105.9 | 55,393 | — |
| random | 100 | 1.420 | 36.74 | 0.9593 | 0.110 | 0.443 | 954.9 | 29,883 | 40000 |
| opacity | 100 | 1.270 | 36.29 | 0.9585 | 0.112 | 0.435 | 957.6 | 31,504 | 40000 |
| tracking_support | 100 | 1.506 | 35.22 | 0.9524 | 0.130 | 0.493 | 919.0 | 29,916 | 40000 |
| lru | 100 | 1.549 | 34.61 | 0.9470 | 0.140 | 0.498 | 917.6 | 28,482 | 40000 |
| learned | 100 | 1.707 | 35.51 | 0.9511 | 0.132 | 0.501 | 915.2 | 28,244 | 40000 |
| learned_no_neighbors | 100 | 1.551 | 35.48 | 0.9513 | 0.130 | 0.505 | 913.3 | 27,985 | 40000 |

*FPS is calculated as processed frames divided by archived elapsed time. These are single-run comparisons with common rendering views within each scene. The Room 0 learned arms use the earlier Replica LGR models. The active-row cap and backend allocator peak measure different quantities.

## Earlier Replica repeated fixed-pose diagnostic

| Scene | Metric | Paired seeds | Mean hybrid − random | Sample SD of deltas |
| --- | --- | --- | --- | --- |
| room1 | Probe translation RMSE (mm) | 3 | +0.0077 | 0.0817 |
| room1 | Final PSNR (dB) | 3 | -2.9219 | 0.2328 |
| room1 | Final LPIPS | 3 | +0.0604 | 0.0050 |
| office2 | Probe translation RMSE (mm) | 3 | -0.0191 | 0.0866 |
| office2 | Final PSNR (dB) | 3 | +0.0504 | 0.0407 |
| office2 | Final LPIPS | 3 | +0.0232 | 0.0009 |

All 42 archived runs match initialization, schedule, optimizer-step count and peak rows within each scene/seed. Across those runs the peak active count was 38,000 under a 40,000-row cap. The two scenes and three seeds support descriptive consistency checks of this fixed-pose protocol. The registration probes use a fixed map and do not measure end-to-end ATE. The hybrid's rendering results differ by scene.

[Extracted Replica metrics and source hashes](replica_archived_metrics.json) · [Independent Replica visibility AP rerun](replica_visibility_recheck.json)
