# Memory management for 3D Gaussian Splatting SLAM

CSCE 585 Machine Learning Systems · Devon Goshorn and Phillip Minghao Li

Can a learned retention score improve rendering, tracking, or throughput over a fitted linear score when both use the same memory controller? The project adds a map-footprint controller, shared opacity pruning and camera/process memory changes to MonoGS. The distilled MLP ranked the offline Taylor proxy better than Ridge. Its online results were mixed across the two budgets where ranking occurred.

Start with [REGRADING_SUMMARY.md](REGRADING_SUMMARY.md) for conclusions and provenance, [RECOVERED_EVIDENCE.md](docs/regrading/RECOVERED_EVIDENCE.md) for original and earlier run records, and [VALIDATION.md](docs/regrading/VALIDATION.md) for exactly which commands passed. The original report, deck and checkpoint are under [submission commit 6094455](https://github.com/DevGosho160/Memory-Management-for-3D-Gaussian-Splatting-SLAM/tree/60944554a341aa8bb71b81579d3c618e1328cba6). This review checkout uses the submitted scoring and SLAM code.

## Implementation

| Path | Role |
|---|---|
| `system/MonoGS/` | Tracker, mapper, Gaussian model, dataset loader, calibration and vendored CUDA kernels |
| `system/common/` | Map-footprint controller, linear and learned scores, offline Taylor labels, teacher and distillation |
| `models/distilled_pruner_mlp.pt` | Frozen submitted MLP, used directly by the online replay |
| `run_experiments.py` | Submitted online runner for baseline, fitted linear and learned policies |
| `train_surrogate_weights.py`, `train_ft_transformer.py` | Snapshot collection, linear fitting, teacher and student training |

At a keyframe, the mapper estimates current and incoming Gaussian storage. When the high watermark is exceeded, it first removes low-opacity Gaussians and ranks surviving candidates only if pressure remains. The fitted linear arm uses seven features. The learned arm uses those features plus three state inputs. The broader system changes include camera/keyframe cleanup, IPC and queue handling, and altered opacity maintenance. The reported baseline is a repaired MonoGS fork configuration with different maintenance and infrastructure. See [AUDIT.md](docs/regrading/AUDIT.md) for file-level differences.

## Setup

**Setup recipe checked against source. Installation and CUDA execution remain unverified here.** The original report identifies an RTX 5060 Ti with 15.93 GiB, but its complete software lock and driver/toolchain manifest were unavailable. This candidate recipe targets Linux x86-64 or WSL2 with Python 3.11, CUDA 12.8 and a compatible driver and C++ compiler, such as GCC 12. Install the compiler, Python venv support, Git, wget, and EGL/GL system libraries for headless Open3D imports first. The submitted [legacy environment](system/MonoGS/DevGosho_environment.yml) is available for older hardware. The runtime wheels supply CUDA runtime libraries. Building the kernels also needs local `nvcc`.

From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install pip==25.1.1 setuptools==80.9.0 wheel==0.45.1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-regrading.txt
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.0  # RTX 50 series. Use your GPU's architecture.
MAX_JOBS=2 python -m pip install --no-build-isolation \
  ./system/MonoGS/submodules/simple-knn \
  ./system/MonoGS/submodules/diff-gaussian-rasterization
python -m pip check
python -c 'import torch, open3d, diff_gaussian_rasterization, simple_knn._C; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.empty(1, device="cuda"))'
```

Keep NumPy at the pinned version because the submitted TUM loader uses `np.unicode_`. LPIPS may fetch AlexNet weights on first use. Save `nvidia-smi`, `nvcc --version`, `python -m pip freeze` and `git rev-parse HEAD` with any new replay.

## Dataset preparation

**Config loading tested. Full download and dataset processing remain untested here.** Run `bash system/MonoGS/scripts/download_tum.sh` from the **repository root**, or extract the official [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) archives directly below `datasets/tum/`.

| Runner key | Directory under `datasets/tum/` | Role in the final report |
|---|---|---|
| `fr1_desk` | `rgbd_dataset_freiburg1_desk` | Training pool and reported online comparison |
| `fr2_xyz` | `rgbd_dataset_freiburg2_xyz` | Training pool |
| `fr3_office` | `rgbd_dataset_freiburg3_long_office_household` | Reported offline holdout and qualitative figure |

Each sequence directory should contain `rgb.txt`, `depth.txt`, `groundtruth.txt`, and the referenced images. The loader performs nearest timestamp association within 0.08 s, then subsamples using its 32 Hz setting. Calibration and depth scale come from `system/MonoGS/configs/rgbd/tum/`. Record the original download hashes locally if you replay the study.

## Online replay

**Flags and generated launcher syntax checked. CUDA execution untested here.** Use the submitted `custom` (fitted linear) and `mlp` (distilled scorer) modes with their shared controller. The submitted `upstream` flag requests the project's historical baseline mode. That mode can exercise the fork's emergency opacity path under a cap. Use a unique output run name.

```bash
# Parse and print the case matrix on the configured environment.
python run_experiments.py --system MonoGS --dataset fr1_desk \
  --pruning-modes upstream,custom,mlp --vram-limits-gb 0.25,0.5,1.0 \
  --single-thread --eval-rendering --no-video --run-name check-matrix --dry-run

# Replay the original comparison settings with the frozen submission checkpoint.
python run_experiments.py --system MonoGS --dataset fr1_desk \
  --pruning-modes upstream,custom,mlp --vram-limits-gb 0.25,0.5,1.0 \
  --seed 0 --single-thread --eval-rendering --no-video \
  --mlp-model-path models/distilled_pruner_mlp.pt --run-name original-style-replay
```

For a quick installation check on a ready GPU, select one policy and one cap, add `--max-frames 100`, and give it a separate run name. A short run can finish before the second-stage scorer is activated. A full run on the reported host took roughly 32–38 minutes online per modified case.

The replay is a reconstruction from the report and source. Table III combines runs dated December 4 and 5 whose exact source revisions, resolved job configs and raw logs were unavailable. The submitted MonoGS launcher accepts the seed option without fully seeding its generated child. Replaying the option cannot establish deterministic repeats. The original runner writes `benchmark_results.csv`, `comparison_summary.md`, and metric charts under `benchmark_results/<run-name>/`. Inspect per-run `run_status.json` and the logs for completion. Use `online_summary.json` for throughput and allocator scope, process telemetry for recorded peaks, and final trajectory/rendering JSON for quality. The allocator values are per process. Map size is a modeled footprint.

## Training and offline evaluation

**Command flags and paths checked against the submitted trainers. Snapshot generation, fitting and evaluation untested here.** The frozen checkpoint is sufficient for online replay. The optional commands below reconstruct collection and training without overwriting the submitted weights. Keep the holdout outside the training input directory.

```bash
python train_surrogate_weights.py --mode collect --segments fr1_desk fr2_xyz \
  --collection-mode none --worker-vram-gb 8 --checkpoint-every-kf 10 \
  --max-workers 1 --seed 0 --output-dir surrogate_results/tum_train
python train_surrogate_weights.py --mode collect --segments fr3_office \
  --collection-mode none --worker-vram-gb 8 --checkpoint-every-kf 10 \
  --max-workers 1 --seed 0 --output-dir surrogate_results/tum_heldout
python train_surrogate_weights.py --mode train --min-opacity-filter 0.1 --seed 0 \
  --snapshots-dir surrogate_results/tum_train/snapshots --output-dir surrogate_results/ridge_fit
python train_ft_transformer.py --min-opacity-filter 0.1 --seed 42 \
  --snapshots-dir surrogate_results/tum_train/snapshots \
  --output-dir surrogate_results/teacher_student \
  --mlp-out surrogate_results/teacher_student/retrained_student.pt
```

The trainers produce fitted weights, validation reports and student/teacher artifacts from supplied snapshots. The exact 118-snapshot holdout, raw prediction vectors and original teacher used for Table II are missing from the audited locations. The submitted student's saved validation metadata agrees with Table II. See [Table II transcription](docs/regrading/table_ii_reported.csv) and the original report in [final_report/main.pdf](final_report/main.pdf).

## Reproduce the archived comparisons without CUDA

The following commands were run during remediation. The configuration checker requires PyYAML. The other commands below use the standard library.

```bash
python scripts/check_reproduction.py
python scripts/check_reported_metrics.py
python scripts/summarize_archived_evidence.py
```

- [Table III transcription](docs/regrading/table_iii_reported.csv) preserves the rounded values in the submitted report. The metric script recomputes outcome differences and the opacity-stage selection shares. Original Figs. 3–4 are available in the PDF. Fresh runner figures will use replay measurements.
- [RECOVERED_EVIDENCE.md](docs/regrading/RECOVERED_EVIDENCE.md) regenerates earlier TUM opacity and Replica summaries from saved metrics and provenance records. The Replica visibility AP check can also be rerun with NumPy and the original local files using `python scripts/recheck_replica_visibility.py <earlier-MonoGS-results-dir>`.
- [PRESENTATION.md](docs/regrading/PRESENTATION.md) lists the targeted changes and gives the command to build an editable version of the existing presentation.
