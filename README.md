# Memory management for 3D Gaussian Splatting SLAM

CSCE 585 Machine Learning Systems · Devon Goshorn and Phillip Minghao Li

**Research question.** Under the same MonoGS memory policy and allocator settings, does a distilled nonlinear Gaussian ranker improve rendering, tracking, or throughput relative to a fitted linear ranker?

The system has three parts. A keyframe-driven controller estimates the Gaussian state footprint and uses high and low watermarks to schedule deletion. A shared opacity filter removes low-opacity primitives before scoring. The remaining candidates are ranked by fitted linear weights or a small MLP distilled from an offline FT-Transformer trained against a first-order opacity-removal proxy. The project also implements queue and camera-state memory optimizations. The proxy measures local loss sensitivity in a mapping window. Long-horizon observability and the effect of deleting groups are separate questions.

The submitted report records an offline ranking advantage and mixed online quality differences. On its single 592-frame TUM run per arm, both revised policies completed all three caps. The reported baseline completed at 1.0 GiB. Its low-cap failures and the revised bundle's roughly 28% lower maximum process allocator peak at 1.0 GiB motivate a controlled infrastructure ablation. See [the evidence package](REGRADING_SUMMARY.md) and [the report addendum](docs/regrading/REPORT_ADDENDUM.md).

## Repository map

| Path | Purpose |
|---|---|
| `system/MonoGS/` | Online tracker, mapper, TUM calibration, evaluators, vendored CUDA extensions |
| `system/common/` | Controller, linear scorer, Taylor labels, teacher/student, metrics |
| `models/distilled_pruner_mlp.pt` | Frozen submission checkpoint |
| `run_experiments.py` | Original benchmark entry point, repaired for clean setup and seed control |
| `train_surrogate_weights.py`, `train_ft_transformer.py` | Snapshot collection, linear fitting, teacher training and MLP distillation |
| `regrading_offline.py`, `scripts/regrading_online.py` | Matched offline scoring and paired online trial runner |
| `final_report/`, `docs/regrading/` | Original report and presentation, audit, numerical evidence and revised talk |

Original submission snapshot [6094455](https://github.com/DevGosho160/Memory-Management-for-3D-Gaussian-Splatting-SLAM/tree/60944554a341aa8bb71b81579d3c618e1328cba6). Read [the source and artifact audit](docs/regrading/AUDIT.md) for baseline provenance and what can be independently verified.

## Environment

The report identifies an RTX 5060 Ti (15.93 GiB). Its full pip freeze, driver, compiler versions and dataset checksums are unavailable. The following **candidate** environment targets Linux x86-64 or WSL2, Python 3.11, an NVIDIA GPU supported by the PyTorch build, and local CUDA 12.8 with a compatible C++ compiler such as GCC 12. NVIDIA's driver must support the toolkit. Allow more host memory and disk space for snapshots than for online-only runs. The remediation validated source, configuration and CPU reanalysis. CUDA extension builds and the training/online workflows still require a GPU smoke test.

Run from the repo root. Install Python, a compiler, the CUDA toolkit, Git, wget, and the system EGL/GL libraries needed to import Open3D/GUI dependencies. Use the environment below or an already working CUDA environment. The older `environment.yml` and `DevGosho_environment.yml` capture legacy dependencies. The wheel supplies CUDA runtime libraries, while extension compilation needs a local `nvcc`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install pip==25.1.1 setuptools==80.9.0 wheel==0.45.1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-regrading.txt
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.0  # RTX 50-series. Set the value for your GPU.
MAX_JOBS=2 python -m pip install --no-build-isolation \
  ./system/MonoGS/submodules/simple-knn \
  ./system/MonoGS/submodules/diff-gaussian-rasterization
python -m pip check
python -c 'import torch, open3d, diff_gaussian_rasterization, simple_knn._C; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.empty(1, device="cuda"))'
python -m pytest -q tests
```

Record `nvidia-smi`, `nvcc --version`, `python -m pip freeze`, `git rev-parse HEAD`, and any transport flag alongside the results. AlexNet-based LPIPS can require an initial weights download. For WSL CUDA IPC failures, use `--cpu-transfer` for every arm of a new matched batch and record the setting. This changes communication overhead.

## Dataset

Run `bash system/MonoGS/scripts/download_tum.sh` **from the repo root**. The runner expects extracted official TUM RGB-D archives below `datasets/tum/`, with `rgb.txt`, `depth.txt`, `groundtruth.txt`, and the referenced images in each sequence directory.

| Key | Extracted directory | Role in the original report |
|---|---|---|
| `fr1_desk` | `rgbd_dataset_freiburg1_desk` | Offline training pool and online sweep |
| `fr2_xyz` | `rgbd_dataset_freiburg2_xyz` | Offline training pool |
| `fr3_office` | `rgbd_dataset_freiburg3_long_office_household` | Held-out offline evaluation. Figure 1 is qualitative |

The loader performs nearest-timestamp RGB, depth and ground-truth association within 0.08 s and subsamples using a 32 Hz setting. It uses the per-sequence intrinsics, distortion, and depth scale in `system/MonoGS/configs/rgbd/tum/`. No external association file is required. Record archive hashes with `sha256sum datasets/tum/*.tgz`; an original hash manifest has not been recovered. The dataset source is [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset).

## Online reproduction and new matched trials

For a single-command plan without CUDA imports:

```bash
python scripts/regrading_online.py --output benchmark_results/paired_plan
```

For a two-run installation check and a six-cell original-style policy sweep:

```bash
python scripts/regrading_online.py --scenes fr1_desk --seeds 0 --budgets 0.5 \
  --max-frames 100 --output benchmark_results/paired_smoke --execute

python run_experiments.py --system MonoGS --dataset fr1_desk --pruning-modes custom,mlp \
  --vram-limits-gb 0.25,0.5,1.0 --seed 0 --single-thread --eval-rendering --no-video \
  --python-exe "$(command -v python)" --run-name original_style_replay
```

A short run can validate the pipeline without triggering budget pruning. Confirm `custom_memory_prune` events in backend telemetry before treating a cell as an active policy comparison. The second command replays current source with original-style view selection. Exact recovery of the report's December 4 and 5 jobs requires their configs, code revisions, logs, and checkpoints. This branch seeds processes explicitly and restores configurations, so fresh numbers are follow-up evidence.

For a same-revision 4-arm ablation at a 0.5 GiB allocator setting:

```bash
python scripts/regrading_online.py --scenes fr1_desk fr3_office --seeds 0 1 2 \
  --budgets 0.5 --modes reference infrastructure custom mlp \
  --output benchmark_results/paired_ablation --execute
python scripts/regrading_online.py --output benchmark_results/paired_ablation --summarize
```

The batch fixes all trajectory frame IDs and every fifth rendering view, including keyframes. Each seed has its own directory. The summary provides mean, sample SD, two-sided Student t intervals for 2–5 trials, and paired MLP-minus-linear differences for runs with verified shared IDs. Intervals for three seeds are wide and describe this scene/configuration. Report completion and OOM separately. A plan, per-seed console logs and run exit codes accompany all attempted runs. Use distinct output roots for re-execution.

| Mode | Behavior | What the comparison tests |
|---|---|---|
| Unmodified public MonoGS | Exact [upstream revision](https://github.com/muskie82/MonoGS/tree/6c9254c319d8bff5caeef65259e6bb0941a9b9f6), with its own original CLI | External reference. The comparable experiment needs a matched evaluator and allocator harness |
| `reference` | Repaired fork's queue, timing and evaluation, original opacity maintenance, no project eviction | Within-fork comparator |
| `infrastructure` | `reference` with keyframe/IPC memory optimization | Transfer and camera-state bundle, with original maintenance |
| `custom` | Infrastructure with budget controller, shared opacity maintenance and fitted linear scoring | Combined maintenance/controller change |
| `mlp` | Same controller, opacity rules and runtime paths as `custom`, with distilled scoring | Deployed policy difference |
| `upstream` | Historical named mode in the fork with legacy emergency Retention option under a VRAM limit | Replay reference for historical source interpretation |
| `none` | Disables built-in pruning as well as project memory management | Stress diagnostic |

To inspect unmodified upstream separately, use a side checkout of the pinned revision with its submodules rather than overwriting the fork:

```bash
git clone https://github.com/muskie82/MonoGS.git ../monogs-original
git -C ../monogs-original checkout 6c9254c319d8bff5caeef65259e6bb0941a9b9f6
git -C ../monogs-original submodule update --init --recursive
```

**Cost.** On the reported machine, 592 frames at 0.26–0.31 FPS took roughly 32–38 minutes online per revised-policy run, excluding final evaluation. A six-run repetition on the same-length sequence would cost roughly 3.2–3.8 GPU-hours. The 12-run two-sequence paired pilot and the 24-run four-arm batch include the longer office sequence. Time one short and one full trial on each scene before committing to the full matrix. Execute serially on one GPU. Report the allocation scope and use separate device sampling if testing application-wide consumption.

## Offline collection, fitting and ranking

Use the frozen student for online evaluation without retraining. Its SHA-256 is `0640cde469bb725c9d5f339f09800a2923cb0734da860266700a8b18fe7b5247`. To create fresh aligned Taylor snapshots, collect the training pool and held-out sequence separately. Plan for multiple hours of GPU time. Snapshot cost depends on how many keyframes survive and how many Gaussians are in each snapshot. Use one small segment first to measure time and disk growth. Preserve original checkpoints by writing to a new path.

```bash
python train_surrogate_weights.py --mode collect --segments fr1_desk fr2_xyz \
  --collection-mode none --worker-vram-gb 8 --checkpoint-every-kf 10 --max-workers 1 \
  --seed 0 --output-dir surrogate_results/tum_train
python train_surrogate_weights.py --mode collect --segments fr3_office \
  --collection-mode none --worker-vram-gb 8 --checkpoint-every-kf 10 --max-workers 1 \
  --seed 0 --output-dir surrogate_results/tum_heldout
python train_surrogate_weights.py --mode train --seed 0 --min-opacity-filter 0.1 \
  --snapshots-dir surrogate_results/tum_train/snapshots --output-dir surrogate_results/ridge_fit
python train_ft_transformer.py --seed 42 --min-opacity-filter 0.1 \
  --snapshots-dir surrogate_results/tum_train/snapshots \
  --output-dir surrogate_results/teacher_student \
  --mlp-out surrogate_results/teacher_student/retrained_student.pt
python regrading_offline.py surrogate_results/tum_heldout/snapshots \
  --checkpoint models/distilled_pruner_mlp.pt \
  --output surrogate_results/frozen_heldout_eval.json
```

The fitting commands save a group-held-out validation report inside the training pool. The held-out scorer compares opacity, uniform, deployed linear and frozen MLP on identical rows with the 0.1 filter, 8,000-row cap per snapshot, log-transformed Taylor labels and deterministic subsampling. Only use checkpoints from trusted sources.

## Table and figure provenance

| Original item | Available reproduction or recovery |
|---|---|
| Fig. 1, office point cloud and rendering | Original PDF has the qualitative figure. The named 3 GiB source map, camera and exact render assets were unavailable. A new qualitative replay can use `fr3_office` with `mlp` and `--vram-limits-gb 3` |
| Table I, Ridge feature weights and definitions | Fitting generates `surrogate_weights.json` and a report. The exact deployed weights are in `DEFAULT_HEURISTIC_WEIGHTS` |
| Table II and Fig. 2, held-out ranking | [Table II transcription](docs/regrading/table_ii_reported.csv) and submitted figure. The original teacher and raw held-out predictions were unavailable. The held-out scorer enables a new same-row student/linear comparison |
| Table III and Figs. 3–4, online | [Table III transcription](docs/regrading/table_iii_reported.csv). Run `python scripts/check_reported_metrics.py` for exact arithmetic on the rounded entries. A new sweep writes `benchmark_results.csv`, `comparison_summary.md`, and metric charts |
| Original slides | The deck embeds the historical charts and narration. [The revised talk](docs/regrading/PRESENTATION.md) links findings to their scope |

## Outputs and interpretation

Per-run outputs include `resolved_config.yml`, frontend/backend telemetry, `run_status.json`, `online_summary.json`, pose and rendering metrics, and pruning summaries when applicable. ATE is SE(3)-aligned trajectory RMSE in metres on disk. PSNR is in dB, SSIM and LPIPS are unitless, and rendering uses the final online map with color refinement off. Telemetry stores bytes and reports maximum per-process PyTorch allocation in MiB. Treat it separately from modeled map bytes, CUDA reserved bytes, and total device memory. The map model uses about 224 B per SH-0 Gaussian including modeled gradient and Adam state. FPS covers the online phase. Wall time includes post-run work and does not measure per-frame latency.

A missing config indicates an incomplete checkout or wrong entry point. Wrong image shape or missing data usually indicates an incorrectly nested archive or calibration. Missing LPIPS assets, a CUDA toolchain mismatch, OOM, and unsupported IPC should be recorded explicitly. A failed result can have partial telemetry. Count it as a failure and exclude its quality entries from successful-run averages. More detail and remaining reproducibility gaps are in [the audit](docs/regrading/AUDIT.md).
