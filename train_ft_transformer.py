"""Train FT-Transformer, Analyze SHAP/Integrated-Gradients Attributions, and Distill 2-Layer MLP.

By default, locates the most recent snapshot directory inside `surrogate_results/`,
augments the 7 heuristic scores with SLAM memory/trajectory state inputs
(`memory_fullness`, `map_size_norm`, `trajectory_progress`), trains an FT-Transformer,
quantifies per-feature contributions via Interventional SHAP and Integrated Gradients
across memory/trajectory regimes, and distills a fast 2-layer MLP model file to
`models/distilled_pruner_mlp.pt` for live SLAM pruning in `run_experiments.py --pruning-modes mlp`.
"""

import argparse
import glob
import os
import sys
import time
from typing import Optional

import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from system.common.transformer_pruner import (
    load_contextual_snapshots,
    save_transformer_analysis_artifacts,
    train_and_analyze_transformer_and_mlp,
)


# ==============================================================================
# FT-TRANSFORMER & DISTILLATION CONFIGURATION
# ==============================================================================
DEFAULT_SURROGATE_ROOT = "surrogate_results"
DEFAULT_RUN_NAME = f"ft_transformer_{time.strftime('%Y%m%d_%H%M%S')}"
DEFAULT_MODEL_OUT_PATH = os.path.join(REPO_ROOT, "models", "distilled_pruner_mlp.pt")

DEFAULT_TARGET_TRANSFORM = "log1p"
DEFAULT_MAX_SAMPLES_PER_SNAPSHOT = 8000
DEFAULT_DEFAULT_VRAM_LIMIT_GB = 8.0
DEFAULT_VAL_FRACTION = 0.25

DEFAULT_FT_EPOCHS = 10
DEFAULT_FT_D_TOKEN = 48
DEFAULT_FT_N_HEADS = 4
DEFAULT_FT_N_LAYERS = 2
DEFAULT_FT_BATCH_SIZE = 4096

DEFAULT_MLP_HIDDEN_DIM = 64
DEFAULT_MLP_EPOCHS = 16

DEFAULT_ATTR_SAMPLES = 2048
DEFAULT_SHAP_PERMUTATIONS = 40
DEFAULT_MIN_OPACITY_FILTER = 0.1
DEFAULT_SEED = 42
# ==============================================================================


def find_latest_snapshots_dir(surrogate_root: str) -> Optional[str]:
    """Finds the newest non-empty `snapshots/` directory under surrogate_results/."""
    abs_root = os.path.abspath(surrogate_root)
    if not os.path.isdir(abs_root):
        return None
    candidates = []
    for entry in os.listdir(abs_root):
        snap_dir = os.path.join(abs_root, entry, "snapshots")
        if os.path.isdir(snap_dir):
            pts = glob.glob(os.path.join(snap_dir, "**", "*.pt"), recursive=True)
            if pts:
                newest_mtime = max(os.path.getmtime(p) for p in pts)
                candidates.append((newest_mtime, snap_dir, len(pts)))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def main():
    parser = argparse.ArgumentParser(
        description="FT-Transformer Pruning Analysis & 2-Layer MLP Distillation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--snapshots-dir", type=str, default=None,
                        help="Path to snapshot .pt directory (defaults to newest non-empty surrogate_results/*/snapshots).")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for FT-Transformer analysis report, plots, and distilled artifacts.")
    parser.add_argument("--mlp-out", type=str, default=DEFAULT_MODEL_OUT_PATH,
                        help="Destination path for the live 2-layer MLP model file.")
    parser.add_argument("--default-vram-limit-gb", type=float, default=DEFAULT_DEFAULT_VRAM_LIMIT_GB,
                        help="Fallback collection VRAM ceiling when not recorded inside snapshot/collection_summary.json.")
    parser.add_argument("--target-transform", choices=["log1p", "rank", "raw"], default=DEFAULT_TARGET_TRANSFORM)
    parser.add_argument("--max-samples-per-snapshot", type=int, default=DEFAULT_MAX_SAMPLES_PER_SNAPSHOT)
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--ft-epochs", type=int, default=DEFAULT_FT_EPOCHS)
    parser.add_argument("--ft-d-token", type=int, default=DEFAULT_FT_D_TOKEN)
    parser.add_argument("--ft-n-heads", type=int, default=DEFAULT_FT_N_HEADS)
    parser.add_argument("--ft-n-layers", type=int, default=DEFAULT_FT_N_LAYERS)
    parser.add_argument("--ft-batch-size", type=int, default=DEFAULT_FT_BATCH_SIZE)
    parser.add_argument("--mlp-hidden-dim", type=int, default=DEFAULT_MLP_HIDDEN_DIM)
    parser.add_argument("--mlp-epochs", type=int, default=DEFAULT_MLP_EPOCHS)
    parser.add_argument("--attr-samples", type=int, default=DEFAULT_ATTR_SAMPLES)
    parser.add_argument("--shap-permutations", type=int, default=DEFAULT_SHAP_PERMUTATIONS)
    parser.add_argument("--min-opacity-filter", type=float, default=DEFAULT_MIN_OPACITY_FILTER,
                        help="Pre-filter training rows to opacity >= threshold to match live post-opacity eviction (<=0 disables).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=None, help="Override compute device ('cuda' or 'cpu').")

    args = parser.parse_args()

    snapshots_dir = args.snapshots_dir or find_latest_snapshots_dir(os.path.join(REPO_ROOT, DEFAULT_SURROGATE_ROOT))
    if not snapshots_dir or not os.path.isdir(snapshots_dir):
        raise FileNotFoundError(
            "Could not locate any surrogate snapshots directory. Pass --snapshots-dir explicitly."
        )

    out_dir = os.path.abspath(args.output_dir) if args.output_dir else os.path.join(REPO_ROOT, DEFAULT_SURROGATE_ROOT, DEFAULT_RUN_NAME)
    dev = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 78)
    print("FT-TRANSFORMER HEURISTIC INTERACTION ANALYSIS & 2-LAYER MLP DISTILLATION")
    print("=" * 78)
    print(f"Snapshots Dir       : {snapshots_dir}")
    print(f"Analysis Output Dir : {out_dir}")
    print(f"2-Layer MLP Output  : {os.path.abspath(args.mlp_out)}")
    print(f"Compute Device      : {dev}")
    print("=" * 78)

    dataset = load_contextual_snapshots(
        snapshot_source=snapshots_dir,
        max_samples_per_snapshot=args.max_samples_per_snapshot,
        target_transform=args.target_transform,
        default_vram_limit_gb=args.default_vram_limit_gb,
        seed=args.seed,
        min_opacity_filter=args.min_opacity_filter,
    )
    print(
        f"[Dataset] Loaded {len(dataset.snapshot_metadata)} snapshots, "
        f"{len(dataset.y):,} samples, {dataset.X.shape[1]} features "
        f"({', '.join(dataset.feature_names)}).",
        flush=True,
    )

    result = train_and_analyze_transformer_and_mlp(
        dataset=dataset,
        val_fraction=args.val_fraction,
        seed=args.seed,
        ft_epochs=args.ft_epochs,
        ft_d_token=args.ft_d_token,
        ft_n_heads=args.ft_n_heads,
        ft_n_layers=args.ft_n_layers,
        ft_batch_size=args.ft_batch_size,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_epochs=args.mlp_epochs,
        n_attr_samples=args.attr_samples,
        n_shap_permutations=args.shap_permutations,
        device=dev,
    )

    artifacts = save_transformer_analysis_artifacts(
        result=result,
        output_dir=out_dir,
        repo_default_mlp_path=os.path.abspath(args.mlp_out),
    )

    ft_m = result["models"]["ft_transformer"]
    mlp_m = result["models"]["distilled_2layer_mlp"]
    unif_m = result["models"]["uniform_baseline"]

    print(f"\n[Done] Pipeline completed in {result['metadata']['total_pipeline_time_s']:.2f}s")
    print(f"  FT-Transformer Val   : R^2={ft_m['r2']:.4f} | Spearman={ft_m['spearman_rho']:+.4f} | Bottom20={ft_m['bottom_20_recall']*100:.1f}%")
    print(f"  Distilled 2L-MLP Val : R^2={mlp_m['r2']:.4f} | Spearman={mlp_m['spearman_rho']:+.4f} | Bottom20={mlp_m['bottom_20_recall']*100:.1f}%")
    print(f"  Uniform Baseline Val : Spearman={unif_m['spearman_rho']:+.4f} | Bottom20={unif_m['bottom_20_recall']*100:.1f}%")
    print(f"  Distillation Match   : R^2={result['distillation']['fidelity_r2']:.4f} | Spearman={result['distillation']['fidelity_spearman']:+.4f}")
    print("\n  SHAP & Integrated Gradients Attribution Ranking:")
    for idx, row in enumerate(result["attribution_ranking"], 1):
        print(
            f"    {idx:2d}. {row['display_name']:<24} | SHAP={row['shap_share_pct']:5.1f}% | "
            f"IG={row['ig_share_pct']:5.1f}% | dir={row['shap_direction']} | rho={row['univariate_spearman']:+.3f}"
        )
    print(f"\n  Report       : {artifacts['report_md']}")
    print(f"  Live 2L-MLP  : {os.path.abspath(args.mlp_out)}")


if __name__ == "__main__":
    main()
