"""Multi-Heuristic Map Pruning System for 3D Gaussian Splatting SLAM.

Implements normalized scoring functions [0, 1] for each pruning heuristic:
  1. Opacity Pruning: higher opacity = higher score
  2. Visibility Pruning: higher observation / view count = higher score
  3. Voxel Grid Pruning: points in sparser / representative voxels = higher score
  4. Volume-based Pruning: well-proportioned covariance / volume = higher score (penalizing floaters & degenerate needles)
  5. Tracking History Pruning: frequency seen in last n frames = higher score
  6. Deterministic Random Pruning: uniform pseudo-random score using stable deterministic hash

Calculates weighted composite scores and removes the lowest-scoring Gaussians until within budget.
Includes a neural network weight adapter (HeuristicWeightNN) for learned weight prediction.
"""

import math
from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Individual Normalized Heuristic Scoring Functions [0, 1]
# ---------------------------------------------------------------------------

def compute_opacity_score(
    opacities: torch.Tensor,
    is_logits: bool = True
) -> torch.Tensor:
    """
    Opacity heuristic score: higher opacity = higher score.
    Returns Tensor[N] in [0.0, 1.0].
    """
    if opacities.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=opacities.device)
    
    op = torch.sigmoid(opacities).squeeze() if is_logits else opacities.squeeze()
    score = torch.clamp(op.float(), 0.0, 1.0)
    return score


def compute_visibility_score(
    visibility_counts: Union[torch.Tensor, np.ndarray, List[int]],
    max_observations: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Visibility heuristic score: higher observation / covisibility count = higher score.
    Returns Tensor[N] in [0.0, 1.0].
    """
    if isinstance(visibility_counts, np.ndarray):
        counts = torch.from_numpy(visibility_counts)
    elif isinstance(visibility_counts, (list, tuple)):
        counts = torch.tensor(visibility_counts)
    else:
        counts = visibility_counts

    if device is not None:
        counts = counts.to(device)
    counts = counts.squeeze().float()

    if counts.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=counts.device)

    if max_observations is None or max_observations <= 0:
        max_obs = float(counts.max().item()) if counts.numel() > 0 else 1.0
        max_obs = max(max_obs, 1.0)
    else:
        max_obs = float(max_observations)

    score = torch.clamp(counts / max_obs, 0.0, 1.0)
    return score


def compute_voxel_grid_score(
    xyz: torch.Tensor,
    voxel_size: float = 0.05,
    representative_opacities: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Voxel grid spatial distribution score:
    Gaussians in sparse or representative voxel locations get higher score (1.0).
    Gaussians clustered densely in redundant voxels receive lower scores (~ 1 / sqrt(N_voxel)).
    If representative_opacities is provided, the single highest-opacity Gaussian per voxel
    is preserved as that voxel's spatial representative with score 1.0 to prevent surface holes.
    Returns Tensor[N] in [0.0, 1.0].
    """
    if xyz.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=xyz.device)

    # Discretize coordinates into voxel indices using memory-efficient in-place offsets
    min_xyz = xyz.min(dim=0).values
    voxel_coords = torch.floor((xyz - min_xyz) / voxel_size).to(torch.int32)
    max_coords = voxel_coords.max(dim=0).values.to(torch.int64)
    stride_y = max_coords[0] + 1
    stride_z = stride_y * (max_coords[1] + 1)

    linear_indices = (
        voxel_coords[:, 0].to(torch.int64)
        + voxel_coords[:, 1].to(torch.int64) * stride_y
        + voxel_coords[:, 2].to(torch.int64) * stride_z
    )
    del voxel_coords

    # Count points per voxel
    _, inverse_indices, counts = torch.unique(
        linear_indices, return_inverse=True, return_counts=True
    )
    del linear_indices

    # Inverted density: isolated points get 1.0, dense voxel points get 1 / sqrt(count)
    point_counts = counts[inverse_indices].float()
    score = torch.rsqrt(point_counts)

    # Protect highest-opacity representative in each occupied voxel so dense clusters never leave holes
    if representative_opacities is not None and representative_opacities.numel() == xyz.shape[0]:
        op_flat = representative_opacities.detach().reshape(-1).float()
        # Deterministic micro tie-breaker guarantees strictly one representative per voxel
        n = op_flat.numel()
        tie_breaker = torch.arange(n, dtype=torch.float32, device=xyz.device) * (1e-6 / max(n, 1))
        key = op_flat + tie_breaker
        max_per_voxel = torch.full((counts.shape[0],), -1e9, dtype=torch.float32, device=xyz.device)
        max_per_voxel.scatter_reduce_(0, inverse_indices, key, reduce="amax", include_self=True)
        rep_mask = key >= (max_per_voxel[inverse_indices] - 1e-12)
        score = torch.where(rep_mask, torch.ones_like(score), score)
        del op_flat, tie_breaker, key, max_per_voxel, rep_mask

    del counts, inverse_indices
    return torch.clamp(score, 0.0, 1.0)


def compute_volume_score(
    scales: torch.Tensor,
    scene_radius: float = 5.0,
    is_log_scale: bool = True,
) -> torch.Tensor:
    """
    Volume / covariance heuristic score:
    Well-scaled, well-proportioned Gaussians get higher score (~1.0).
    Extremely large "floaters" (> 0.1 * scene_radius) or degenerate near-zero splats get lower score.
    Returns Tensor[N] in [0.0, 1.0].
    """
    if scales.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=scales.device)

    actual_scales = torch.exp(scales) if is_log_scale else scales
    max_scale = actual_scales.max(dim=1).values
    # Volume is proportional to product of the 3 axes
    volume = actual_scales[:, 0] * actual_scales[:, 1] * actual_scales[:, 2]

    # Floater penalty: scale exceeding threshold
    floater_threshold = 0.1 * scene_radius
    floater_penalty = torch.clamp((max_scale - floater_threshold) / (floater_threshold + 1e-6), 0.0, 1.0)

    # Sub-sampled median volume avoids full GPU RadixSort scratch allocations
    sub_sample = volume[::20] if volume.numel() > 100 else volume
    median_vol = float(sub_sample.median().item()) if sub_sample.numel() > 0 else 1e-4
    median_vol = max(median_vol, 1e-8)
    tiny_penalty = torch.clamp(1.0 - (volume / (median_vol * 0.01 + 1e-12)), 0.0, 1.0)

    # Healthy volume score is high when both floater and tiny penalties are low
    score = 1.0 - torch.clamp(floater_penalty * 0.7 + tiny_penalty * 0.3, 0.0, 1.0)
    return torch.clamp(score, 0.0, 1.0)


def compute_tracking_history_score(
    hits_in_last_n: Union[torch.Tensor, np.ndarray, List[int]],
    window_n_frames: int = 20,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Tracking history score: how many frames was the Gaussian seen in the last n frames.
    Higher count in recent window = higher score.
    Returns Tensor[N] in [0.0, 1.0].
    """
    if isinstance(hits_in_last_n, np.ndarray):
        hits = torch.from_numpy(hits_in_last_n)
    elif isinstance(hits_in_last_n, (list, tuple)):
        hits = torch.tensor(hits_in_last_n)
    else:
        hits = hits_in_last_n

    if device is not None:
        hits = hits.to(device)
    hits = hits.squeeze().float()

    if hits.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=hits.device)

    n_window = max(float(window_n_frames), 1.0)
    score = torch.clamp(hits / n_window, 0.0, 1.0)
    return score


def compute_det_random_score(
    ids_or_count: Union[torch.Tensor, np.ndarray, int],
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Deterministic pseudo-random score using SplitMix64 hash.
    Uniformly distributed in [0.0, 1.0) and completely reproducible.
    Returns Tensor[N] in [0.0, 1.0].
    """
    if isinstance(ids_or_count, int):
        ids = torch.arange(ids_or_count, dtype=torch.int64, device=device)
    elif isinstance(ids_or_count, np.ndarray):
        ids = torch.from_numpy(ids_or_count).to(device=device, dtype=torch.int64)
    else:
        ids = ids_or_count.to(device=device, dtype=torch.int64)

    if ids.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=ids.device)

    # 64-bit SplitMix-style hash (using signed int64 constants for PyTorch cross-platform compatibility)
    s = int(seed) & 0xFFFFFFFF
    z = (ids ^ s) * -4658895280553007687
    z = (z ^ (z >> 30)) * -7723592293110705685
    z = z ^ (z >> 31)
    
    # Map lowest 32 bits to [0, 1)
    u32 = (z & 0xFFFFFFFF).float()
    score = u32 / 4294967296.0
    return torch.clamp(score, 0.0, 1.0)


def compute_gaussian_size_score(
    model_or_params: Any,
    explicit_bit_sizes: Optional[Union[torch.Tensor, np.ndarray, List[float]]] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Gaussian size (in bits) heuristic score:
    Measures the memory footprint / representation bit size of each Gaussian.
    Returns Tensor[N] normalized in [0.0, 1.0]:
      - Larger (by # bits) Gaussians get higher scores (~ 1.0).
      - Smaller (by # bits) Gaussians get lower scores (~ 0.0).

    Bit size accounts for:
      - Fixed geometry & opacity parameters: 11 floats x 32 bits = 352 bits.
      - Color / Spherical Harmonics coefficients:
        * Degree 0 (DC only, 3 floats) = 96 bits.
        * Degree 1 (4x3 = 12 floats) = 384 bits.
        * Degree 2 (9x3 = 27 floats) = 864 bits.
        * Degree 3 (16x3 = 48 floats) = 1536 bits.
      - Active coefficient bits / parameter variance: Gaussians with higher-order
        frequencies or larger entropy require more bits to store and optimize.
    """
    if explicit_bit_sizes is not None:
        if isinstance(explicit_bit_sizes, np.ndarray):
            bits = torch.from_numpy(explicit_bit_sizes).to(device=device, dtype=torch.float32)
        elif isinstance(explicit_bit_sizes, (list, tuple)):
            bits = torch.tensor(explicit_bit_sizes, device=device, dtype=torch.float32)
        else:
            bits = explicit_bit_sizes.to(device=device, dtype=torch.float32)
        if bits.numel() == 0:
            return torch.zeros(0, dtype=torch.float32, device=device)
        b_min = bits.min()
        b_max = bits.max()
        if (b_max - b_min) > 1e-4:
            score = (bits - b_min) / (b_max - b_min)
        else:
            score = torch.clamp(bits / 2000.0, 0.0, 1.0)
        return torch.clamp(score, 0.0, 1.0)

    # 1. MonoGS GaussianModel
    if hasattr(model_or_params, "get_xyz"):
        xyz = model_or_params.get_xyz
        N = xyz.shape[0] if xyz is not None else 0
        dev = xyz.device if xyz is not None else (device or torch.device("cpu"))
        if N == 0:
            return torch.zeros(0, dtype=torch.float32, device=dev)

        # Base geometric parameters: xyz(3), rot(4), scale(3), opacity(1) = 11 floats @ 32 bits = 352 bits
        base_bits = 352.0
        
        # Color & SH features: _features_dc is (N, 1, 3), _features_rest is (N, K, 3)
        sh_dc = getattr(model_or_params, "_features_dc", None)
        dc_bits = (sh_dc.shape[1] * sh_dc.shape[2] * 32.0) if (sh_dc is not None and sh_dc.ndim >= 3) else 96.0

        sh_rest = getattr(model_or_params, "_features_rest", None)
        if sh_rest is not None and isinstance(sh_rest, torch.Tensor) and sh_rest.numel() > 0:
            # Active SH rest bits: each non-negligible coefficient takes 3 * 32 = 96 bits
            rest_mag = sh_rest.abs().sum(dim=[1, 2])
            max_rest_mag = rest_mag.max().item() if rest_mag.numel() > 0 else 1.0
            max_rest_mag = max(max_rest_mag, 1e-6)
            sh_rest_bits = (rest_mag / max_rest_mag) * (sh_rest.shape[1] * sh_rest.shape[2] * 32.0)
        else:
            sh_rest_bits = torch.zeros(N, device=dev, dtype=torch.float32)

        # Scale variance / geometric complexity: higher eccentricity requires higher bit precision
        scales = model_or_params.get_scaling
        if scales is not None and scales.numel() > 0:
            scale_ratio = (scales.max(dim=-1).values / (scales.min(dim=-1).values + 1e-6)).clamp(1.0, 10.0)
            precision_bits = (scale_ratio - 1.0) * 16.0
        else:
            precision_bits = torch.zeros(N, device=dev, dtype=torch.float32)

        total_bits = base_bits + dc_bits + sh_rest_bits + precision_bits

    # 2. SGS-SLAM params dictionary
    elif isinstance(model_or_params, dict) and "means3D" in model_or_params:
        xyz = model_or_params["means3D"]
        N = xyz.shape[0] if xyz is not None else 0
        dev = xyz.device if xyz is not None else (device or torch.device("cpu"))
        if N == 0:
            return torch.zeros(0, dtype=torch.float32, device=dev)

        # Base: means3D(3x32=96), unnorm_rotations(4x32=128), log_scales(3x32=96), logit_opacities(1x32=32) = 352 bits
        base_bits = 352.0
        # Color: rgb_colors(3x32=96)
        color_bits = 96.0

        # Semantics or extra features if present
        extra_bits = 0.0
        if "semantic_colors" in model_or_params and model_or_params["semantic_colors"] is not None:
            sc = model_or_params["semantic_colors"]
            if isinstance(sc, torch.Tensor) and sc.ndim >= 2:
                extra_bits = sc.shape[1] * 32.0

        log_scales = model_or_params.get("log_scales", None)
        if log_scales is not None and log_scales.numel() > 0:
            scales = torch.exp(log_scales)
            scale_ratio = (scales.max(dim=-1).values / (scales.min(dim=-1).values + 1e-6)).clamp(1.0, 10.0)
            precision_bits = (scale_ratio - 1.0) * 16.0
        else:
            precision_bits = torch.zeros(N, device=dev, dtype=torch.float32)

        total_bits = (base_bits + color_bits + extra_bits) + precision_bits

    else:
        return torch.ones(0, dtype=torch.float32, device=device or torch.device("cpu"))

    # Normalize to [0, 1]: larger bit sizes receive higher scores
    b_min = total_bits.min()
    b_max = total_bits.max()
    if (b_max - b_min) > 1e-4:
        score = (total_bits - b_min) / (b_max - b_min)
    else:
        score = torch.clamp(total_bits / 2000.0, 0.0, 1.0)

    return torch.clamp(score, 0.0, 1.0)

# Alias
compute_bit_size_score = compute_gaussian_size_score


# ---------------------------------------------------------------------------
# Neural Network Adapter for Learned Weight Prediction
# ---------------------------------------------------------------------------

class HeuristicWeightNN(nn.Module):
    """
    Small neural network that predicts dynamic heuristic weights based on scene and map state.
    Allows optimizing pruning weights end-to-end or via reinforcement learning.
    """

    def __init__(self, state_dim: int = 8, num_heuristics: int = 7, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_heuristics),
        )
        # Default initialization biased towards uniform weights
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, state_vector: torch.Tensor) -> torch.Tensor:
        """Outputs normalized weights [w_opacity, w_vis, w_voxel, w_vol, w_track, w_rand, w_size] summing to 1.0."""
        logits = self.net(state_vector)
        return F.softmax(logits, dim=-1)


# ---------------------------------------------------------------------------
# Multi-Heuristic Pruning Coordinator
# ---------------------------------------------------------------------------

class MultiHeuristicPruner:
    """Coordinates normalized multi-heuristic scoring, weighted combination, and map pruning."""

    HEURISTIC_NAMES = [
        "opacity",
        "visibility",
        "voxel_grid",
        "volume_based",
        "tracking_history",
        "det_random",
        "gaussian_size",
    ]

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        voxel_size: float = 0.05,
        tracking_window_frames: int = 20,
        seed: int = 42,
        weight_nn: Optional[HeuristicWeightNN] = None,
        mlp_model: Optional[nn.Module] = None,
    ):
        """
        Args:
            weights: Dictionary of weights (defaults to equal weight for each heuristic).
            voxel_size: Voxel size in meters for voxel grid pruning.
            tracking_window_frames: Number of recent frames for tracking history.
            seed: Seed for deterministic random pruning.
            weight_nn: Optional Neural Network model for dynamic weight prediction.
            mlp_model: Optional DistilledPruningMLP predicting direct per-Gaussian importance scores.
        """
        # Equal default weights summing to ~1.0
        default_weights = {name: round(1.0 / len(self.HEURISTIC_NAMES), 4) for name in self.HEURISTIC_NAMES}
        if weights:
            # Map alias 'bit_size' -> 'gaussian_size'
            normalized_in = dict(weights)
            if "bit_size" in normalized_in and "gaussian_size" not in normalized_in:
                normalized_in["gaussian_size"] = normalized_in.pop("bit_size")
            default_weights.update(normalized_in)

        # Normalize weights so sum equals 1.0
        total = sum(default_weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in default_weights.items()}
        else:
            self.weights = {k: 1.0 / len(self.HEURISTIC_NAMES) for k in self.HEURISTIC_NAMES}

        self.voxel_size = float(voxel_size)
        self.tracking_window_frames = int(tracking_window_frames)
        self.seed = int(seed)
        self.weight_nn = weight_nn
        self.mlp_model = mlp_model

        # Tracking history buffer: stores (frame_idx, sorted unique gaussian IDs ndarray)
        self.tracking_history_buffer: Dict[int, List[int]] = {}
        self._window_hits: List[Tuple[int, np.ndarray]] = []
        # Lifetime observation counter indexed by non-negative integer gaussian_id
        self._lifetime_counts: np.ndarray = np.zeros(4096, dtype=np.int32)
        self._recorded_frames: set = set()

    def set_mlp_model(self, mlp_model: Optional[nn.Module]):
        """Attaches or clears the distilled 2-layer MLP scoring model."""
        self.mlp_model = mlp_model

    def reset_history(self):
        """Resets sliding-window and lifetime tracking observations on SLAM reset."""
        self.tracking_history_buffer.clear()
        self._window_hits.clear()
        self._lifetime_counts.fill(0)
        self._recorded_frames.clear()

    def update_weights(self, new_weights: Dict[str, float]):
        """Update heuristic weights dynamically."""
        total = sum(new_weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in new_weights.items()}

    def record_tracking_hit(self, gaussian_ids: Union[torch.Tensor, np.ndarray, List[int]], current_frame: int):
        """Records tracking visibility hits for the current frame in O(M log M) without Python ID loops."""
        if isinstance(gaussian_ids, torch.Tensor):
            arr = gaussian_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        elif isinstance(gaussian_ids, np.ndarray):
            arr = gaussian_ids.astype(np.int64, copy=False)
        else:
            arr = np.asarray(list(gaussian_ids), dtype=np.int64)

        if arr.size > 0:
            unique_ids = np.unique(arr.ravel())
        else:
            unique_ids = np.empty(0, dtype=np.int64)

        f_idx = int(current_frame)
        cutoff = f_idx - self.tracking_window_frames
        self._window_hits = [(f, u) for (f, u) in self._window_hits if f >= cutoff and f != f_idx]
        self._window_hits.append((f_idx, unique_ids))

        # Accumulate lifetime observations once per frame so converged background points are preserved
        if unique_ids.size > 0 and f_idx not in self._recorded_frames:
            pos_ids = unique_ids[unique_ids >= 0]
            if pos_ids.size > 0:
                max_id = int(pos_ids.max())
                if max_id >= len(self._lifetime_counts):
                    new_cap = max(max_id + 1, len(self._lifetime_counts) * 2)
                    grown = np.zeros(new_cap, dtype=np.int32)
                    grown[:len(self._lifetime_counts)] = self._lifetime_counts
                    self._lifetime_counts = grown
                self._lifetime_counts[pos_ids] += 1
            self._recorded_frames.add(f_idx)

    def get_lifetime_obs_vector(
        self,
        current_ids: Union[torch.Tensor, np.ndarray, List[int]],
        device: torch.device,
    ) -> torch.Tensor:
        """Returns accumulated lifetime observations per active Gaussian ID."""
        if isinstance(current_ids, torch.Tensor):
            ids = current_ids.detach().cpu().numpy().astype(np.int64, copy=False).ravel()
        elif isinstance(current_ids, list):
            ids = np.asarray(current_ids, dtype=np.int64).ravel()
        else:
            ids = np.asarray(current_ids, dtype=np.int64).ravel()

        out = np.zeros(len(ids), dtype=np.float32)
        if len(ids) > 0:
            valid = (ids >= 0) & (ids < len(self._lifetime_counts))
            if np.any(valid):
                out[valid] = self._lifetime_counts[ids[valid]].astype(np.float32)
        return torch.from_numpy(out).to(device)

    def get_tracking_hits_vector(
        self,
        current_ids: Union[torch.Tensor, np.ndarray, List[int]],
        current_frame: int,
        device: torch.device
    ) -> torch.Tensor:
        """Returns tensor of hit counts in the last n frames for each active Gaussian."""
        if isinstance(current_ids, torch.Tensor):
            ids = current_ids.detach().cpu().numpy().astype(np.int64, copy=False).ravel()
        elif isinstance(current_ids, list):
            ids = np.asarray(current_ids, dtype=np.int64).ravel()
        else:
            ids = np.asarray(current_ids, dtype=np.int64).ravel()

        cutoff = int(current_frame) - self.tracking_window_frames
        hits = np.zeros(len(ids), dtype=np.float32)

        if len(ids) > 0 and self._window_hits:
            for f_idx, hit_ids in self._window_hits:
                if f_idx >= cutoff and hit_ids.size > 0:
                    hits += np.isin(ids, hit_ids, assume_unique=False)

        if self.tracking_history_buffer:
            for i, gid in enumerate(ids):
                buf = self.tracking_history_buffer.get(int(gid))
                if buf:
                    hits[i] += float(sum(1 for f in buf if f >= cutoff))

        return torch.from_numpy(hits).to(device)

    def compute_all_scores(
        self,
        model_or_data: Any,
        current_frame: int = 0,
        scene_radius: float = 5.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Computes normalized score tensors [0, 1] for all 7 heuristics.
        Supports both MonoGS GaussianModel and SGS-SLAM dictionary format.
        """
        scores = {}

        # 1. MonoGS GaussianModel
        if hasattr(model_or_data, "get_xyz"):
            xyz = model_or_data.get_xyz
            N = xyz.shape[0]
            device = xyz.device
            if N == 0:
                for name in self.HEURISTIC_NAMES:
                    scores[name] = torch.zeros(0, dtype=torch.float32, device=device)
                return scores

            opacities = model_or_data.get_opacity
            scales = model_or_data.get_scaling
            n_obs = getattr(model_or_data, "n_obs", torch.zeros(N, device=device))

            # Per-Gaussian unique IDs when available (fallback to origin keyframe ID or range)
            meta = getattr(model_or_data, "metadata", None)
            if meta is not None and hasattr(meta, "gaussian_id") and meta.gaussian_id.numel() == N:
                ids = meta.gaussian_id
            else:
                ids = getattr(model_or_data, "unique_kfIDs", torch.arange(N, device=device))

            # Opacity
            scores["opacity"] = compute_opacity_score(opacities, is_logits=False)

            # Visibility: blend current-window n_obs with lifetime observations so out-of-window anchors persist
            win_obs = n_obs.to(device=device, dtype=torch.float32) if isinstance(n_obs, torch.Tensor) else torch.as_tensor(n_obs, device=device, dtype=torch.float32)
            lifetime_obs = self.get_lifetime_obs_vector(ids, device)
            effective_obs = torch.maximum(win_obs, lifetime_obs)
            scores["visibility"] = compute_visibility_score(effective_obs, device=device)

            # Voxel Grid (preserve highest-opacity representative per 5cm voxel)
            scores["voxel_grid"] = compute_voxel_grid_score(
                xyz, voxel_size=self.voxel_size, representative_opacities=scores["opacity"]
            )

            # Volume-based
            scores["volume_based"] = compute_volume_score(scales, scene_radius=scene_radius, is_log_scale=False)

            hits = self.get_tracking_hits_vector(ids, current_frame, device)
            scores["tracking_history"] = compute_tracking_history_score(hits, self.tracking_window_frames, device)

            # Deterministic Random
            scores["det_random"] = compute_det_random_score(ids, seed=self.seed, device=device)

            # Gaussian Size (Bit Size)
            scores["gaussian_size"] = compute_gaussian_size_score(model_or_data, device=device)
            scores["bit_size"] = scores["gaussian_size"]

        # 2. SGS-SLAM dictionary format
        elif isinstance(model_or_data, dict) and "means3D" in model_or_data:
            xyz = model_or_data["means3D"]
            N = xyz.shape[0]
            device = xyz.device
            if N == 0:
                for name in self.HEURISTIC_NAMES:
                    scores[name] = torch.zeros(0, dtype=torch.float32, device=device)
                scores["bit_size"] = torch.zeros(0, dtype=torch.float32, device=device)
                return scores

            logit_opacities = model_or_data.get("logit_opacities", torch.zeros((N, 1), device=device))
            log_scales = model_or_data.get("log_scales", torch.zeros((N, 3), device=device))
            vis = model_or_data.get("visibility", torch.ones(N, device=device))
            ids = model_or_data.get("ids", torch.arange(N, device=device))

            scores["opacity"] = compute_opacity_score(logit_opacities, is_logits=True)
            win_vis = vis.to(device=device, dtype=torch.float32) if isinstance(vis, torch.Tensor) else torch.as_tensor(vis, device=device, dtype=torch.float32)
            lifetime_vis = self.get_lifetime_obs_vector(ids, device)
            scores["visibility"] = compute_visibility_score(torch.maximum(win_vis, lifetime_vis), device=device)
            scores["voxel_grid"] = compute_voxel_grid_score(
                xyz, voxel_size=self.voxel_size, representative_opacities=scores["opacity"]
            )
            scores["volume_based"] = compute_volume_score(log_scales, scene_radius=scene_radius, is_log_scale=True)

            hits = self.get_tracking_hits_vector(ids, current_frame, device)
            scores["tracking_history"] = compute_tracking_history_score(hits, self.tracking_window_frames, device)
            scores["det_random"] = compute_det_random_score(ids, seed=self.seed, device=device)

            # Gaussian Size (Bit Size)
            scores["gaussian_size"] = compute_gaussian_size_score(model_or_data, device=device)
            scores["bit_size"] = scores["gaussian_size"]

        else:
            raise ValueError(f"Unsupported model format: {type(model_or_data)}")

        return scores

    @staticmethod
    def compute_min_opacity_mask(model_or_data: Any, min_opacity: float = 0.1) -> torch.Tensor:
        """Returns a boolean mask for Gaussians with opacity < min_opacity.

        Guards against emptying the entire map by preserving the highest-opacity Gaussian.
        Supports both MonoGS ``GaussianModel`` and SGS-SLAM parameter dicts.
        """
        if hasattr(model_or_data, "get_opacity"):
            opacity = model_or_data.get_opacity.reshape(-1)
        elif isinstance(model_or_data, dict) and "logit_opacities" in model_or_data:
            opacity = torch.sigmoid(model_or_data["logit_opacities"]).reshape(-1)
        elif isinstance(model_or_data, dict) and "means3D" in model_or_data:
            n = int(model_or_data["means3D"].shape[0])
            return torch.zeros(n, dtype=torch.bool, device=model_or_data["means3D"].device)
        else:
            raise ValueError(f"Unsupported model format for opacity mask: {type(model_or_data)}")

        n = int(opacity.shape[0])
        if n == 0 or float(min_opacity) <= 0.0:
            return torch.zeros(n, dtype=torch.bool, device=opacity.device)

        prune_mask = opacity < float(min_opacity)
        if int(prune_mask.sum().item()) == n:
            prune_mask = prune_mask.clone()
            prune_mask[torch.argmax(opacity)] = False
        return prune_mask

    def compute_composite_score(
        self,
        scores_dict: Dict[str, torch.Tensor],
        state_vector: Optional[torch.Tensor] = None,
        context_features: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        """
        Computes composite importance scores per Gaussian (higher = keep, lower = prune first).
        Uses the distilled 2-layer MLP when attached; otherwise computes weighted linear sum.
        """
        first_tensor = next(iter(scores_dict.values()))
        N = first_tensor.shape[0]
        device = first_tensor.device

        if N == 0:
            return torch.zeros(0, dtype=torch.float32, device=device)

        if self.mlp_model is not None and hasattr(self.mlp_model, "predict_scores"):
            return self.mlp_model.predict_scores(scores_dict, context_features=context_features)

        # Dynamic weights from NN if available
        if self.weight_nn is not None and state_vector is not None:
            nn_weights = self.weight_nn(state_vector.to(device)).squeeze()
            weights_map = {name: float(nn_weights[i].item()) for i, name in enumerate(self.HEURISTIC_NAMES)}
        else:
            weights_map = self.weights

        composite = torch.zeros(N, dtype=torch.float32, device=device)
        processed = set()
        for name, score_t in scores_dict.items():
            canonical = "gaussian_size" if name in ["bit_size", "gaussian_size"] else name
            if canonical in processed:
                continue
            w = weights_map.get(canonical, weights_map.get(name, 0.0))
            composite += w * score_t.squeeze()
            processed.add(canonical)

        return composite

    def select_gaussians_to_prune(
        self,
        composite_score: torch.Tensor,
        num_to_prune: int,
        min_survivors: int = 1,
    ) -> torch.Tensor:
        """
        Sorts Gaussians by composite score ascending and selects lowest scoring points.
        Returns boolean prune_mask where True indicates point to be removed.
        """
        N = composite_score.shape[0]
        prune_mask = torch.zeros(N, dtype=torch.bool, device=composite_score.device)

        if num_to_prune <= 0 or N <= min_survivors:
            return prune_mask

        actual_prune = min(num_to_prune, N - min_survivors)
        # Select lowest scoring points using topk (avoids sorting entire array)
        _, prune_indices = torch.topk(composite_score, actual_prune, largest=False)
        prune_mask[prune_indices] = True
        return prune_mask
