import time

# ==============================================================================
# SURROGATE TRAINING CONFIGURATION (Edit options below or override via CLI)
# ==============================================================================

# Pipeline stage: "all" (collect + train + validate), "collect", "train", or "validate"
DEFAULT_MODE = "all"

# Benchmark slicing preset for speedup:
#   * "micro" : Representative short high-stress TUM segments (~100 frames each, ~1-2 min)
#   * "full"  : Full TUM sequences
DEFAULT_BENCHMARK_PRESET = "micro"

# Representative high-stress training segments: (dataset_key, start_frame, end_frame, segment_name)
MICRO_BENCHMARK_SEGMENTS = [
    ("fr1_desk", 0, 100, "fr1_desk_init_sweep"),
    ("fr1_desk", 300, 420, "fr1_desk_fast_revisit"),
    ("fr3_office", 1150, 1250, "fr3_office_exploration"),
]

# Held-out micro-benchmark segment for fast multi-fidelity validation (never used in snapshot training)
DEFAULT_VALIDATION_SEGMENT = ("fr3_office", 420, 520, "fr3_office_val_revisit")

# Snapshot collection settings
DEFAULT_COLLECTION_MEMORY_MODE = "none"   # "none" (pruning disabled) or "custom" (lightly constrained)
DEFAULT_WORKER_VRAM_LIMIT_GB = 8.0        # Per-worker GPU memory cap for safe parallel execution
DEFAULT_CHECKPOINT_EVERY_KF = 10           # Dump snapshot every K keyframes
DEFAULT_MAX_WORKERS = 1                   # Parallel subprocess workers across GPUs/processes

# Offline regression & contribution analysis settings
DEFAULT_TARGET_TRANSFORM = "log1p"        # "log1p", "rank", or "raw"
DEFAULT_MAX_SAMPLES_PER_SNAPSHOT = 15000  # Subsample cap per snapshot (None = use all points)
DEFAULT_VAL_FRACTION = 0.30               # Held-out snapshot/segment validation fraction
DEFAULT_PERM_REPEATS = 8

    # Fast multi-fidelity validation settings (Learned Surrogate Weights vs Uniform Baseline)
DEFAULT_VALIDATE_WEIGHTS = False
DEFAULT_VALIDATION_VRAM_GB = 0.70         # Tight VRAM ceiling so pruning actively triggers
DEFAULT_MULTI_FIDELITY_MIN_PSNR = 10.0
DEFAULT_MULTI_FIDELITY_MAX_ATE_M = 0.25

# Output paths & runtime
DEFAULT_OUTPUT_ROOT = "surrogate_results"
DEFAULT_RUN_NAME = f"surrogate_{time.strftime('%Y%m%d_%H%M%S')}"
DEFAULT_SEED = 0
DEFAULT_PYTHON_EXE = None
# ==============================================================================

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from system.common.surrogate_trainer import (
    DEFAULT_UNIFORM_WEIGHTS,
    HEURISTIC_NAMES,
    load_surrogate_snapshots,
    save_surrogate_analysis_artifacts,
    train_and_analyze_surrogates,
)
from run_experiments import TUM_SEQUENCES, get_python_executable


def _parse_segment_spec(spec: str) -> Tuple[str, int, int, str]:
    """Parses 'dataset[:start:end[:name]]' into (dataset_key, start_frame, end_frame, segment_name)."""
    parts = [p.strip() for p in spec.split(":") if p.strip()]
    ds = parts[0]
    if len(parts) == 1:
        return (ds, 0, -1, f"{ds}_full")
    start = int(parts[1])
    end = int(parts[2]) if len(parts) >= 3 else -1
    name = parts[3] if len(parts) >= 4 else f"{ds}_f{start}_{end if end > 0 else 'end'}"
    return (ds, start, end, name)


def _run_monogs_worker(
    python_exe: str,
    dataset_key: str,
    start_frame: int,
    end_frame: int,
    segment_name: str,
    run_dir: str,
    memory_mode: str,
    vram_limit_gb: Optional[float],
    heuristic_weights: Dict[str, float],
    seed: int = 0,
    eval_rendering: bool = False,
    snapshot_dir: Optional[str] = None,
    checkpoint_every_kf: int = 2,
    gpu_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Launches a self-contained MonoGS child run (either snapshot collection or validation)."""
    os.makedirs(run_dir, exist_ok=True)
    seq_folder = TUM_SEQUENCES.get(dataset_key, dataset_key)
    dataset_path = os.path.abspath(os.path.join(REPO_ROOT, "datasets", "tum", seq_folder))
    base_cfg_path = os.path.abspath(os.path.join(REPO_ROOT, "system", "MonoGS", "configs", "rgbd", "tum", f"{dataset_key}.yaml"))
    if not os.path.isfile(base_cfg_path):
        raise FileNotFoundError(f"Missing MonoGS sequence config: {base_cfg_path}")

    repo_esc = REPO_ROOT.replace("\\", "/")
    out_esc = os.path.abspath(run_dir).replace("\\", "/")
    ds_esc = dataset_path.replace("\\", "/")
    cfg_esc = base_cfg_path.replace("\\", "/")
    snap_esc = os.path.abspath(snapshot_dir).replace("\\", "/") if snapshot_dir else ""

    script_path = os.path.abspath(os.path.join(run_dir, "surrogate_worker.py"))
    code = f"""import os
import sys
import json
import time
import traceback
import random
import numpy as np
import open3d as o3d
import torch
import torch.multiprocessing as mp

repo_root = "{repo_esc}"
monogs_root = os.path.join(repo_root, "system", "MonoGS")
for p in (repo_root, monogs_root):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import wandb
except ImportError:
    class DummyWandb:
        def init(self, *a, **kw): return self
        def log(self, *a, **kw): pass
        def finish(self, *a, **kw): pass
    wandb = DummyWandb()

from utils.config_utils import load_config
from slam import SLAM

if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    wandb.init(mode="disabled")

    config = load_config("{cfg_esc}")
    config["Results"]["save_results"] = True
    config["Results"]["save_dir"] = "{out_esc}"
    config["Results"]["use_gui"] = False
    config["Results"]["eval_rendering"] = {bool(eval_rendering)}
    config["Results"]["use_wandb"] = False
    config["Results"]["color_refinement"] = False
    seed = {int(seed)}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    o3d.utility.random.seed(seed)
    config.setdefault("Experiment", {{}})["seed"] = seed

    config["Dataset"]["dataset_path"] = "{ds_esc}"
    config["Dataset"]["start_frame"] = {int(start_frame)}
    config["Dataset"]["end_frame"] = {int(end_frame)}
    config["Dataset"]["max_frames"] = -1

    vram_limit = {vram_limit_gb if vram_limit_gb is not None else "None"}
    memory_mode = "{memory_mode}"
    weights = {json.dumps(heuristic_weights)}

    if vram_limit is not None:
        try:
            from project_utils.memory_limit import limit_gpu_memory
            limit_gpu_memory(float(vram_limit))
        except Exception as e:
            print(f"[Worker] limit_gpu_memory warning: {{e}}", flush=True)

    if memory_mode == "none":
        config["disable_memory_management"] = True
        config["MemoryManagement"] = {{"disabled": True, "mode": "none", "vram_limit_gb": vram_limit}}
        config["vram_limit_gb"] = vram_limit
    elif memory_mode == "custom":
        config["MemoryManagement"] = {{
            "mode": "custom",
            "disabled": False,
            "vram_limit_gb": vram_limit,
            "heuristic_weights": weights,
        }}
        config["use_custom_memory_controller"] = True
        config["vram_limit_gb"] = vram_limit

    if {bool(snapshot_dir is not None)}:
        config["SurrogateSnapshot"] = {{
            "enabled": True,
            "output_dir": "{snap_esc}",
            "dataset_name": "{dataset_key}",
            "segment_name": "{segment_name}",
            "checkpoint_every_kf": {int(checkpoint_every_kf)},
        }}

    t0 = time.time()
    status = "completed"
    err = None
    try:
        slam = SLAM(config, save_dir="{out_esc}", gpu_limit_mem=vram_limit)
        slam.run()
    except torch.cuda.OutOfMemoryError as e:
        status = "OOM_Crash"
        err = str(e)
    except Exception:
        status = "Failed"
        err = traceback.format_exc()

    with open(os.path.join("{out_esc}", "worker_status.json"), "w", encoding="utf-8") as f:
        json.dump({{"status": status, "error": err, "elapsed_s": time.time() - t0}}, f, indent=2)
"""
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code)

    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    t0 = time.time()
    proc = subprocess.run(
        [python_exe, script_path],
        cwd=os.path.abspath(os.path.join(REPO_ROOT, "system", "MonoGS")),
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed_s = time.time() - t0

    with open(os.path.join(run_dir, "run.log"), "w", encoding="utf-8") as f:
        f.write("=== STDOUT ===\n" + proc.stdout + "\n=== STDERR ===\n" + proc.stderr)

    # Parse available metrics
    res: Dict[str, Any] = {
        "segment_name": segment_name,
        "dataset": dataset_key,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "memory_mode": memory_mode,
        "vram_limit_gb": vram_limit_gb,
        "returncode": proc.returncode,
        "wall_time_s": round(elapsed_s, 2),
        "status": "Missing worker status" if proc.returncode == 0 else f"Failed ({proc.returncode})",
        "ate_rmse_m": None,
        "psnr": None,
        "ssim": None,
        "lpips": None,
        "pruned_gaussians": 0,
        "pruned_size_mb": 0.0,
        "final_gaussians": None,
        "peak_vram_mb": None,
    }

    worker_status = os.path.join(run_dir, "worker_status.json")
    if os.path.exists(worker_status):
        try:
            with open(worker_status, "r", encoding="utf-8") as f:
                ws = json.load(f)
                if ws.get("status") == "OOM_Crash":
                    res["status"] = "OOM_Crash"
                elif ws.get("status") == "completed" and proc.returncode == 0:
                    res["status"] = "Success"
                elif ws.get("status") == "Failed":
                    res["status"] = "Failed"
        except Exception:
            pass

    stats_file = os.path.join(run_dir, "plot", "stats_final.json")
    if os.path.exists(stats_file):
        try:
            with open(stats_file, "r", encoding="utf-8") as f:
                res["ate_rmse_m"] = json.load(f).get("rmse")
        except Exception:
            pass

    psnr_file = os.path.join(run_dir, "psnr", "before_opt", "final_result.json")
    if os.path.exists(psnr_file):
        try:
            with open(psnr_file, "r", encoding="utf-8") as f:
                pd = json.load(f)
                res["psnr"] = pd.get("mean_psnr")
                res["ssim"] = pd.get("mean_ssim")
                res["lpips"] = pd.get("mean_lpips")
        except Exception:
            pass

    prune_file = os.path.join(run_dir, "pruning_summary.json")
    if os.path.exists(prune_file):
        try:
            with open(prune_file, "r", encoding="utf-8") as f:
                pf = json.load(f)
                res["pruned_gaussians"] = pf.get("pruned_gaussians_count", 0)
                res["pruned_size_mb"] = pf.get("pruned_size_mb", 0.0)
                res["final_gaussians"] = pf.get("final_gaussian_count")
        except Exception:
            pass

    # Read backend telemetry CSV for exact peak CUDA allocated bytes
    import glob
    import csv as _csv
    backend_csvs = sorted(glob.glob(os.path.join(run_dir, "telemetry_backend_*.csv")))
    if backend_csvs:
        try:
            max_alloc = 0
            with open(backend_csvs[-1], "r", encoding="utf-8") as f:
                reader = _csv.DictReader(f)
                for row in reader:
                    val = int(row.get("cuda_peak_allocated_bytes") or row.get("cuda_max_allocated_bytes") or 0)
                    max_alloc = max(max_alloc, val)
            if max_alloc > 0:
                res["peak_vram_mb"] = round(max_alloc / (1024 ** 2), 2)
        except Exception:
            pass

    return res


def collect_snapshots_parallel(
    segments: Sequence[Tuple[str, int, int, str]],
    snapshots_dir: str,
    runs_dir: str,
    python_exe: str,
    memory_mode: str = "none",
    vram_limit_gb: Optional[float] = 3.5,
    checkpoint_every_kf: int = 2,
    max_workers: int = 2,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Collects static surrogate snapshots in parallel across representative micro-benchmark segments."""
    os.makedirs(snapshots_dir, exist_ok=True)
    os.makedirs(runs_dir, exist_ok=True)

    try:
        import torch
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        num_gpus = 0

    max_workers = max(1, min(int(max_workers), len(segments)))
    print(f"[SnapshotCollection] Launching {len(segments)} segment(s) with max_workers={max_workers} "
          f"(mode={memory_mode}, vram_cap={vram_limit_gb} GB/worker, ckpt_every={checkpoint_every_kf} kf)...", flush=True)

    results: List[Dict[str, Any]] = []
    t_start = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {}
        for idx, (ds, s_f, e_f, seg_name) in enumerate(segments):
            gpu_id = (idx % num_gpus) if num_gpus > 1 else None
            seg_run_dir = os.path.join(runs_dir, seg_name)
            fut = pool.submit(
                _run_monogs_worker,
                python_exe=python_exe,
                dataset_key=ds,
                start_frame=s_f,
                end_frame=e_f,
                segment_name=seg_name,
                run_dir=seg_run_dir,
                memory_mode=memory_mode,
                vram_limit_gb=vram_limit_gb,
                heuristic_weights=DEFAULT_UNIFORM_WEIGHTS,
                seed=seed,
                eval_rendering=False,
                snapshot_dir=snapshots_dir,
                checkpoint_every_kf=checkpoint_every_kf,
                gpu_id=gpu_id,
            )
            futures[fut] = seg_name

        for fut in concurrent.futures.as_completed(futures):
            seg_name = futures[fut]
            res = fut.result()
            results.append(res)
            print(f"  [Done] Segment '{seg_name}': status={res['status']}, wall={res['wall_time_s']}s", flush=True)

    print(f"[SnapshotCollection] Finished all {len(segments)} segments in {time.time() - t_start:.1f}s.", flush=True)
    return results


def validate_weights_multi_fidelity(
    python_exe: str,
    val_segment: Tuple[str, int, int, str],
    learned_weights: Dict[str, float],
    uniform_weights: Dict[str, float],
    validation_dir: str,
    vram_limit_gb: float = 1.0,
    seed: int = 0,
    min_psnr_threshold: float = 10.0,
    max_ate_m_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Compares Uniform Baseline vs Learned Surrogate Weights on a held-out micro-benchmark segment."""
    ds, s_f, e_f, seg_name = val_segment
    os.makedirs(validation_dir, exist_ok=True)
    candidates = [
        ("Uniform Baseline", uniform_weights),
        ("Learned Surrogate", learned_weights),
    ]

    print(f"\n[Validation] Multi-Fidelity Comparison on '{seg_name}' ({ds} [{s_f}:{e_f}], limit={vram_limit_gb} GB)...", flush=True)
    out_rows = []
    for label, w_dict in candidates:
        slug = label.lower().replace(" ", "_")
        res = _run_monogs_worker(
            python_exe=python_exe,
            dataset_key=ds,
            start_frame=s_f,
            end_frame=e_f,
            segment_name=f"{seg_name}_{slug}",
            run_dir=os.path.join(validation_dir, slug),
            memory_mode="custom",
            vram_limit_gb=vram_limit_gb,
            heuristic_weights=w_dict,
            seed=seed,
            eval_rendering=True,
            snapshot_dir=None,
        )
        fidelity_pass = (
            res["status"] == "Success"
            and (res["psnr"] is None or res["psnr"] >= min_psnr_threshold)
            and (res["ate_rmse_m"] is None or res["ate_rmse_m"] <= max_ate_m_threshold)
        )
        res["label"] = label
        res["weights"] = w_dict
        res["multi_fidelity_pass"] = bool(fidelity_pass)
        out_rows.append(res)
        ate_cm = f"{res['ate_rmse_m']*100:.2f} cm" if res["ate_rmse_m"] is not None else "-"
        psnr_s = f"{res['psnr']:.2f} dB" if res["psnr"] is not None else "-"
        print(f"  -> {label:<18}: status={res['status']}, ATE={ate_cm}, PSNR={psnr_s}, "
              f"Pruned={res['pruned_gaussians']:,} ({res['pruned_size_mb']:.2f} MB), "
              f"PeakVRAM={res['peak_vram_mb']} MB, time={res['wall_time_s']}s", flush=True)

    summary = {"segment": val_segment, "vram_limit_gb": vram_limit_gb, "candidates": out_rows}
    with open(os.path.join(validation_dir, "validation_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Offline Surrogate Training & Pruning Heuristic Contribution Analyzer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=["all", "collect", "train", "validate"], default=DEFAULT_MODE)
    parser.add_argument("--preset", choices=["micro", "full"], default=DEFAULT_BENCHMARK_PRESET,
                        help="Segment preset for snapshot collection ('micro' = fast short high-stress slices).")
    parser.add_argument("--segments", type=str, nargs="*", default=None,
                        help="Explicit segment specs 'dataset:start:end[:name]', e.g. fr1_desk:0:100 fr1_desk:300:420.")
    parser.add_argument("--snapshots-dir", type=str, default=None,
                        help="Directory containing (or to save) surrogate snapshot .pt files.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for trained surrogate weights, analysis report, and plots.")
    parser.add_argument("--collection-mode", choices=["none", "custom"], default=DEFAULT_COLLECTION_MEMORY_MODE)
    parser.add_argument("--worker-vram-gb", type=float, default=DEFAULT_WORKER_VRAM_LIMIT_GB)
    parser.add_argument("--checkpoint-every-kf", type=int, default=DEFAULT_CHECKPOINT_EVERY_KF)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--target-transform", choices=["log1p", "rank", "raw"], default=DEFAULT_TARGET_TRANSFORM)
    parser.add_argument("--max-samples-per-snapshot", type=int, default=DEFAULT_MAX_SAMPLES_PER_SNAPSHOT)
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--validate", action="store_true", default=None,
                        help="Validate learned weights against uniform baseline on held-out micro-benchmark.")
    parser.add_argument("--no-validate", action="store_true", default=False)
    parser.add_argument("--validate-segment", type=str, default=None,
                        help="Validation segment spec 'dataset:start:end[:name]'.")
    parser.add_argument("--validation-vram-gb", type=float, default=DEFAULT_VALIDATION_VRAM_GB)
    parser.add_argument("--min-opacity-filter", type=float, default=0.1,
                        help="Pre-filter training rows to opacity >= threshold to match live post-opacity eviction (<=0 disables).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--python-exe", type=str, default=DEFAULT_PYTHON_EXE)

    args = parser.parse_args()

    out_root = os.path.abspath(args.output_dir) if args.output_dir else os.path.join(REPO_ROOT, DEFAULT_OUTPUT_ROOT, DEFAULT_RUN_NAME)
    snapshots_dir = os.path.abspath(args.snapshots_dir) if args.snapshots_dir else os.path.join(out_root, "snapshots")
    runs_dir = os.path.join(out_root, "collection_runs")
    python_exe = get_python_executable("MonoGS", args.python_exe)

    if args.segments:
        segments = [_parse_segment_spec(s) for s in args.segments]
    elif args.preset == "full":
        segments = [(ds, 0, -1, f"{ds}_full") for ds in ["fr1_desk", "fr2_xyz", "fr3_office"]]
    else:
        segments = list(MICRO_BENCHMARK_SEGMENTS)

    val_segment = _parse_segment_spec(args.validate_segment) if args.validate_segment else DEFAULT_VALIDATION_SEGMENT
    do_validate = (args.mode in ["all", "validate"]) and (not args.no_validate) and (
        args.validate if args.validate is not None else DEFAULT_VALIDATE_WEIGHTS
    )

    print("=" * 78)
    print("3DGS SLAM OFFLINE SURROGATE TRAINING & HEURISTIC CONTRIBUTION ANALYSIS")
    print("=" * 78)
    print(f"Mode                : {args.mode}")
    print(f"Output Directory    : {out_root}")
    print(f"Snapshots Directory : {snapshots_dir}")
    print(f"Python Executable   : {python_exe}")
    print("=" * 78)

    # 1. Collect Snapshots (Parallel Micro-Benchmarks)
    if args.mode in ["all", "collect"]:
        collect_results = collect_snapshots_parallel(
            segments=segments,
            snapshots_dir=snapshots_dir,
            runs_dir=runs_dir,
            python_exe=python_exe,
            memory_mode=args.collection_mode,
            vram_limit_gb=args.worker_vram_gb,
            checkpoint_every_kf=args.checkpoint_every_kf,
            max_workers=args.max_workers,
            seed=args.seed,
        )
        os.makedirs(out_root, exist_ok=True)
        with open(os.path.join(out_root, "collection_summary.json"), "w", encoding="utf-8") as f:
            json.dump(collect_results, f, indent=2)
        if any(run["status"] != "Success" for run in collect_results):
            raise SystemExit("Snapshot collection failed. See collection_summary.json and worker logs.")

    # 2. Offline Surrogate Regression & Contribution Analysis
    weights_file = os.path.join(out_root, "surrogate_weights.json")
    analysis_result = None
    if args.mode in ["all", "train"]:
        t0 = time.perf_counter()
        dataset = load_surrogate_snapshots(
            snapshots_dir,
            max_samples_per_snapshot=args.max_samples_per_snapshot,
            target_transform=args.target_transform,
            seed=args.seed,
            min_opacity_filter=args.min_opacity_filter,
        )
        analysis_result = train_and_analyze_surrogates(
            dataset=dataset,
            val_fraction=args.val_fraction,
            seed=args.seed,
            n_perm_repeats=DEFAULT_PERM_REPEATS,
        )
        artifacts = save_surrogate_analysis_artifacts(analysis_result, out_root)
        print(f"\n[SurrogateTraining] Completed regression & analysis in {time.perf_counter() - t0:.2f}s!")
        print(f"  Primary Model : {analysis_result['metadata']['primary_model'].upper()}")
        print("  Contribution Ranking (Most -> Least Influential):")
        for idx, r in enumerate(analysis_result["contribution_ranking"], 1):
            print(f"    {idx}. {r['display_name']:<20} | Share={r['contribution_share_pct']:5.1f}% | "
                  f"Perm dR^2={r['perm_delta_r2']:+.5f} | Spearman={r['univariate_spearman']:+.3f} | "
                  f"NNLS_w={r['nnls_weight']:.4f}")
        print(f"  Saved Report  : {artifacts['report_md']}")
        print(f"  Saved Weights : {artifacts['weights_json']}")

    # 3. Fast Multi-Fidelity Validation (Learned Weights vs Uniform Baseline)
    if do_validate:
        if os.path.exists(weights_file):
            with open(weights_file, "r", encoding="utf-8") as f:
                learned_weights = json.load(f)["recommended_weights"]
        elif analysis_result is not None:
            learned_weights = analysis_result["metadata"]["recommended_weights"]
        else:
            raise FileNotFoundError(f"Could not find trained weights file: {weights_file}")

        val_summary = validate_weights_multi_fidelity(
            python_exe=python_exe,
            val_segment=val_segment,
            learned_weights=learned_weights,
            uniform_weights=DEFAULT_UNIFORM_WEIGHTS,
            validation_dir=os.path.join(out_root, "validation"),
            vram_limit_gb=args.validation_vram_gb,
            seed=args.seed,
            min_psnr_threshold=DEFAULT_MULTI_FIDELITY_MIN_PSNR,
            max_ate_m_threshold=DEFAULT_MULTI_FIDELITY_MAX_ATE_M,
        )
        # Append validation table to surrogate_report.md if present
        report_md = os.path.join(out_root, "surrogate_report.md")
        if os.path.exists(report_md):
            lines = [
                "",
                "## 4. Held-Out Multi-Fidelity Validation (Learned Surrogate vs Uniform Default)",
                "",
                f"- **Validation Segment**: `{val_segment[3]}` (`{val_segment[0]}` frames `{val_segment[1]}:{val_segment[2]}`, VRAM limit `{args.validation_vram_gb} GB`)",
                "",
                "| Configuration | Status | ATE RMSE (cm) | PSNR (dB) | SSIM | Peak VRAM (MB) | Pruned Gaussians | Pruned Size (MB) | Wall Time (s) |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
            for c in val_summary["candidates"]:
                ate_s = f"{c['ate_rmse_m']*100:.2f}" if c["ate_rmse_m"] is not None else "-"
                psnr_s = f"{c['psnr']:.2f}" if c["psnr"] is not None else "-"
                ssim_s = f"{c['ssim']:.3f}" if c["ssim"] is not None else "-"
                vram_s = f"{c['peak_vram_mb']:.1f}" if c["peak_vram_mb"] is not None else "-"
                lines.append(
                    f"| **{c['label']}** | {c['status']} | {ate_s} | {psnr_s} | {ssim_s} | "
                    f"{vram_s} | {c['pruned_gaussians']:,} | {c['pruned_size_mb']:.2f} | {c['wall_time_s']:.1f} |"
                )
            with open(report_md, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
