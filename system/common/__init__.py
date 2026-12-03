"""Common memory management, pruning, and evaluation utilities for 3DGS SLAM."""

from .bitwise_controller import BitwiseMemoryController, MemoryControllerStatus
from .multi_heuristic_pruner import (
    MultiHeuristicPruner,
    HeuristicWeightNN,
    compute_opacity_score,
    compute_visibility_score,
    compute_voxel_grid_score,
    compute_volume_score,
    compute_tracking_history_score,
    compute_det_random_score,
    compute_gaussian_size_score,
    compute_bit_size_score,
)
from .metrics_tracker import MetricsTracker
from .video_renderer import MapVideoRenderer
from .surrogate_trainer import (
    compute_taylor_opacity_sensitivity,
    save_surrogate_snapshot,
    load_surrogate_snapshots,
    train_and_analyze_surrogates,
    save_surrogate_analysis_artifacts,
)
from .transformer_pruner import (
    CONTEXT_FEATURE_NAMES,
    ALL_TRANSFORMER_FEATURES,
    FTTransformerPruner,
    DistilledPruningMLP,
    compute_context_feature_vector,
    load_contextual_snapshots,
    train_and_analyze_transformer_and_mlp,
    save_transformer_analysis_artifacts,
    save_distilled_mlp,
    load_distilled_mlp,
)

__all__ = [
    "BitwiseMemoryController",
    "MemoryControllerStatus",
    "MultiHeuristicPruner",
    "HeuristicWeightNN",
    "compute_opacity_score",
    "compute_visibility_score",
    "compute_voxel_grid_score",
    "compute_volume_score",
    "compute_tracking_history_score",
    "compute_det_random_score",
    "compute_gaussian_size_score",
    "compute_bit_size_score",
    "MetricsTracker",
    "MapVideoRenderer",
    "compute_taylor_opacity_sensitivity",
    "save_surrogate_snapshot",
    "load_surrogate_snapshots",
    "train_and_analyze_surrogates",
    "save_surrogate_analysis_artifacts",
    "CONTEXT_FEATURE_NAMES",
    "ALL_TRANSFORMER_FEATURES",
    "FTTransformerPruner",
    "DistilledPruningMLP",
    "compute_context_feature_vector",
    "load_contextual_snapshots",
    "train_and_analyze_transformer_and_mlp",
    "save_transformer_analysis_artifacts",
    "save_distilled_mlp",
    "load_distilled_mlp",
]
