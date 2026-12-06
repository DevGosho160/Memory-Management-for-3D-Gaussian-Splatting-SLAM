"""Bitwise Memory Controller for 3D Gaussian Splatting SLAM.

Measures VRAM usage (or RAM fallback) + incoming Gaussians in bytes on each keyframe,
compares against user-defined VRAM max limit, and signals when and how much to prune.
"""

import math
import os
import torch
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any

try:
    import psutil
except ImportError:
    psutil = None


DEFAULT_MAP_LIMIT_SCALE = 0.1
DEFAULT_MIN_MAP_LIMIT_MBITS = 150.0
DEFAULT_BASE_VRAM_OVERHEAD_MB = 200.0
DEFAULT_MAP_LOW_WATERMARK_FRACTION = 0.85


def compute_scaled_map_limit_mb(
    vram_limit_gb: Optional[float],
    map_limit_scale: Optional[float] = DEFAULT_MAP_LIMIT_SCALE,
    min_map_limit_mbits: float = DEFAULT_MIN_MAP_LIMIT_MBITS,
    explicit_map_limit_mb: Optional[float] = None,
    base_overhead_mb: float = DEFAULT_BASE_VRAM_OVERHEAD_MB,
) -> Optional[float]:
    """Derives a Gaussian map memory cap in MiB from available VRAM above runtime overhead.

    Uses ``max(map_limit_scale * max(0, vram_limit_mb - base_overhead_mb), min_map_mb)``
    where ``min_map_mb`` converts ``min_map_limit_mbits`` megabits (10^6 bits) to
    MiB (1024^2 bytes) so reported ``Final Map (Mbits)`` respects the floor.
    Explicit overrides always take precedence.
    """
    if explicit_map_limit_mb is not None:
        return float(explicit_map_limit_mb)
    if vram_limit_gb is None or float(vram_limit_gb) <= 0:
        return None
    if map_limit_scale is None or float(map_limit_scale) <= 0:
        return None
    vram_mb = float(vram_limit_gb) * 1024.0
    available_vram_mb = max(0.0, vram_mb - max(0.0, float(base_overhead_mb)))
    scaled_mb = float(map_limit_scale) * available_vram_mb
    min_mb = (float(min_map_limit_mbits) * 1_000_000.0) / (8.0 * (1024.0 ** 2))
    return max(scaled_mb, min_mb)


@dataclass
class MemoryControllerStatus:
    should_prune: bool
    current_vram_bytes: int
    map_gaussian_bytes: int
    incoming_gaussians_count: int
    incoming_bytes: int
    predicted_vram_bytes: int
    predicted_map_bytes: int
    vram_max_limit_bytes: int
    effective_limit_bytes: int
    excess_bytes: int
    required_prune_count: int
    bytes_per_gaussian: int
    utilization_fraction: float
    budget_mode: str = "vram"
    map_max_limit_bytes: int = 0


class BitwiseMemoryController:
    """Bitwise / byte-accurate memory controller that monitors map + VRAM and bounds footprint."""

    def __init__(
        self,
        vram_limit_bytes: Optional[int] = None,
        vram_limit_gb: Optional[float] = None,
        map_limit_bytes: Optional[int] = None,
        map_limit_mb: Optional[float] = None,
        map_limit_scale: Optional[float] = None,
        min_map_limit_mbits: float = DEFAULT_MIN_MAP_LIMIT_MBITS,
        base_overhead_mb: float = DEFAULT_BASE_VRAM_OVERHEAD_MB,
        map_low_watermark_fraction: Optional[float] = None,
        budget_mode: str = "auto",
        headroom_fraction: float = 0.22,
        default_bytes_per_gaussian: int = 240,
        min_map_survivors: int = 2000,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            vram_limit_bytes: Max total VRAM limit in bytes.
            vram_limit_gb: Max total VRAM limit in GB (takes precedence over vram_limit_bytes).
            map_limit_bytes: Max Gaussian map (+ incoming batch) high-watermark limit in bytes.
            map_limit_mb: Max Gaussian map (+ incoming batch) high-watermark limit in MB.
            map_limit_scale: Optional fraction of net VRAM above ``base_overhead_mb`` used to
                derive ``map_limit_mb`` via ``max(scale * max(0, vram_mb - overhead_mb), min_mbits)``.
            min_map_limit_mbits: Minimum floor in megabits (default 150 Mbits) when scaling
                ``map_limit_mb`` from ``vram_limit_*``.
            base_overhead_mb: Fixed runtime CUDA/renderer/context overhead subtracted before
                scaling the map budget from total VRAM (default 200 MB).
            map_low_watermark_fraction: Hysteresis target fraction in ``(0, 1]`` when a map
                limit triggers (e.g., ``0.85`` triggers at 100% and prunes to 85%). Defaults
                to ``0.85`` when derived via ``map_limit_scale``, or ``1.0`` when omitted for
                exact fixed-cap callers.
            budget_mode:
                * "map"  : Triggers when (map_gaussian_size + incoming_gaussian_size) > high watermark
                           (plus headroom-guarded VRAM safety check when vram_limit is also configured)
                           and prunes down to low watermark.
                * "vram" : Bounds process VRAM while subtracting non-map runtime overhead so
                           (map_gaussian_size + incoming_gaussian_size) respects available map headroom.
                * "auto" : Uses "map" if map_limit_* is provided (or derived via map_limit_scale),
                           otherwise "vram".
            headroom_fraction: Fraction of VRAM limit reserved for working transient allocations in "vram" mode.
            default_bytes_per_gaussian: Initial fallback estimate of bytes per Gaussian.
            min_map_survivors: Safety floor in "vram" mode preventing map collapse from fixed CUDA overhead.
            device: Target torch device.
        """
        if vram_limit_gb is not None:
            self.vram_limit_bytes = int(float(vram_limit_gb) * (1024 ** 3))
        elif vram_limit_bytes is not None:
            self.vram_limit_bytes = int(vram_limit_bytes)
        else:
            self.vram_limit_bytes = None

        if map_limit_mb is not None:
            self.map_limit_bytes = int(float(map_limit_mb) * (1024 ** 2))
        elif map_limit_bytes is not None:
            self.map_limit_bytes = int(map_limit_bytes)
        else:
            self.map_limit_bytes = None

        derived_from_scale = False
        if (
            self.map_limit_bytes is None
            and self.vram_limit_bytes is not None
            and map_limit_scale is not None
            and float(map_limit_scale) > 0
            and str(budget_mode).lower() != "vram"
        ):
            scaled_mb = compute_scaled_map_limit_mb(
                float(self.vram_limit_bytes) / (1024 ** 3),
                map_limit_scale=map_limit_scale,
                min_map_limit_mbits=min_map_limit_mbits,
                base_overhead_mb=base_overhead_mb,
            )
            if scaled_mb is not None:
                self.map_limit_bytes = int(round(scaled_mb * (1024 ** 2)))
                derived_from_scale = True

        if budget_mode == "auto":
            self.budget_mode = "map" if self.map_limit_bytes is not None else "vram"
        else:
            self.budget_mode = str(budget_mode).lower()

        if map_low_watermark_fraction is None:
            low_wm = DEFAULT_MAP_LOW_WATERMARK_FRACTION if derived_from_scale else 1.0
        else:
            low_wm = float(map_low_watermark_fraction)
        self.map_low_watermark_fraction = min(1.0, max(0.05, low_wm))

        self.map_limit_scale = float(map_limit_scale) if map_limit_scale is not None else None
        self.min_map_limit_mbits = float(min_map_limit_mbits)
        self.base_overhead_mb = float(base_overhead_mb)
        self.headroom_fraction = float(headroom_fraction)
        self.default_bytes_per_gaussian = int(default_bytes_per_gaussian)
        self.min_map_survivors = int(min_map_survivors)
        self.device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

        # Telemetry history
        self.peak_vram_bytes = 0
        self.peak_ram_bytes = 0
        self.history = []

    def estimate_map_bytes(
        self,
        model_or_params: Any,
        current_gaussian_count: int,
        bytes_per_gaussian: int,
    ) -> int:
        """Computes exact GPU memory footprint (bytes) of active Gaussians in the map."""
        if hasattr(model_or_params, "get_total_bytes"):
            return int(model_or_params.get_total_bytes())
        return max(0, int(current_gaussian_count) * int(bytes_per_gaussian))

    def get_current_vram_bytes(self) -> int:
        """Returns max(allocated, reserved) VRAM in bytes (or process RSS RAM if CPU/CUDA unavailable)."""
        if torch.cuda.is_available() and self.device.type == "cuda":
            allocated = torch.cuda.memory_allocated(self.device)
            reserved = torch.cuda.memory_reserved(self.device)
            # Allocator limits cap reserved pages (including fragmentation), so track the max.
            current = max(allocated, reserved)
            self.peak_vram_bytes = max(self.peak_vram_bytes, reserved, allocated)
            return current
        else:
            # Fallback to system RAM (RSS)
            rss = self.get_current_ram_bytes()
            self.peak_ram_bytes = max(self.peak_ram_bytes, rss)
            return rss

    def get_current_ram_bytes(self) -> int:
        """Returns current process RSS in bytes."""
        if psutil is not None:
            return psutil.Process(os.getpid()).memory_info().rss
        return 0

    def estimate_bytes_per_gaussian(self, model_or_params: Any) -> int:
        """Dynamically computes the exact byte size of a Gaussian including optimizer moments."""
        # Direct support for containers reporting total bytes
        if hasattr(model_or_params, "get_total_bytes") and hasattr(model_or_params, "__len__"):
            n = len(model_or_params)
            if n > 0:
                return max(model_or_params.get_total_bytes() // n, self.default_bytes_per_gaussian)

        total_param_bytes = 0
        num_gaussians = 0

        # Check MonoGS GaussianModel
        if hasattr(model_or_params, "get_xyz"):
            xyz = model_or_params.get_xyz
            num_gaussians = xyz.shape[0] if xyz is not None else 0
            if num_gaussians > 0:
                # Sum parameter tensor sizes
                for attr in ["_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"]:
                    t = getattr(model_or_params, attr, None)
                    if t is not None and isinstance(t, torch.Tensor):
                        total_param_bytes += t.nelement() * t.element_size()
                
                # In Adam optimization, each trainable tensor stores exp_avg and exp_avg_sq (2x)
                # plus gradients (1x), totaling 4x parameter storage in active optimizer
                bytes_per_point = total_param_bytes // num_gaussians
                active_bytes_per_gaussian = bytes_per_point * 4
                return max(active_bytes_per_gaussian, self.default_bytes_per_gaussian)

        # Check SGS-SLAM params dictionary
        elif isinstance(model_or_params, dict) and "means3D" in model_or_params:
            means = model_or_params["means3D"]
            num_gaussians = means.shape[0] if means is not None else 0
            if num_gaussians > 0:
                for k, v in model_or_params.items():
                    if isinstance(v, torch.Tensor) and v.shape[0] == num_gaussians:
                        total_param_bytes += v.nelement() * v.element_size()
                bytes_per_point = total_param_bytes // num_gaussians
                active_bytes_per_gaussian = bytes_per_point * 4
                return max(active_bytes_per_gaussian, self.default_bytes_per_gaussian)

        return self.default_bytes_per_gaussian

    def _compute_vram_excess_with_reclaim(
        self,
        current_vram: int,
        map_bytes: int,
        incoming_bytes: int,
        predicted_map_bytes: int,
    ) -> Tuple[int, int, int, int]:
        """Evaluates headroom-guarded VRAM excess and reclaims CUDA IPC/cache once if needed."""
        dynamic_incoming_headroom = int(incoming_bytes * 1.35)
        static_headroom = int(self.vram_limit_bytes * self.headroom_fraction)
        effective_headroom_bytes = max(static_headroom, dynamic_incoming_headroom)
        effective_vram_limit = max(0, self.vram_limit_bytes - effective_headroom_bytes)

        def _compute_excess(vram_bytes: int) -> Tuple[int, int]:
            non_map_overhead = max(0, vram_bytes - map_bytes)
            available_map_limit = max(0, effective_vram_limit - non_map_overhead)
            return vram_bytes + incoming_bytes, max(0, predicted_map_bytes - available_map_limit)

        predicted_vram, excess_bytes = _compute_excess(current_vram)
        if excess_bytes > 0 and torch.cuda.is_available() and self.device.type == "cuda":
            if hasattr(torch.cuda, "ipc_collect"):
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
            if torch.cuda.memory_reserved(self.device) > torch.cuda.memory_allocated(self.device):
                torch.cuda.empty_cache()
            current_vram = self.get_current_vram_bytes()
            predicted_vram, excess_bytes = _compute_excess(current_vram)

        return current_vram, predicted_vram, excess_bytes, effective_vram_limit

    def check_keyframe(
        self,
        current_model_or_params: Any,
        incoming_gaussians_count: int = 0,
        current_gaussian_count: Optional[int] = None,
    ) -> MemoryControllerStatus:
        """
        On a new keyframe:
        1. Measures map Gaussian memory size (bytes) + incoming Gaussian size (bytes), and process VRAM.
        2. Compares (map_gaussian_size + incoming_gaussian_size) against the active limit.
        3. Signals whether to perform pruning and exact point count to remove until within limit.
        """
        if current_gaussian_count is None:
            if hasattr(current_model_or_params, "__len__"):
                current_gaussian_count = len(current_model_or_params)
            elif hasattr(current_model_or_params, "get_xyz") and current_model_or_params.get_xyz is not None:
                current_gaussian_count = current_model_or_params.get_xyz.shape[0]
            elif isinstance(current_model_or_params, dict) and "means3D" in current_model_or_params:
                current_gaussian_count = current_model_or_params["means3D"].shape[0]
            else:
                current_gaussian_count = 0

        current_vram = self.get_current_vram_bytes()
        bytes_per_gaussian = self.estimate_bytes_per_gaussian(current_model_or_params)
        map_bytes = self.estimate_map_bytes(current_model_or_params, current_gaussian_count, bytes_per_gaussian)
        incoming_bytes = int(incoming_gaussians_count) * int(bytes_per_gaussian)
        predicted_map_bytes = map_bytes + incoming_bytes
        predicted_vram = current_vram + incoming_bytes

        # 1. Explicit Map Budget Mode: trigger when (map_gaussian_size + incoming_gaussian_size) > limit
        # (and also guard against VRAM headroom overflow when vram_limit_bytes is configured)
        if self.budget_mode == "map":
            target_limit = self.map_limit_bytes if self.map_limit_bytes is not None else self.vram_limit_bytes
            if target_limit is None or target_limit <= 0:
                status = MemoryControllerStatus(
                    should_prune=False,
                    current_vram_bytes=current_vram,
                    map_gaussian_bytes=map_bytes,
                    incoming_gaussians_count=incoming_gaussians_count,
                    incoming_bytes=incoming_bytes,
                    predicted_vram_bytes=predicted_vram,
                    predicted_map_bytes=predicted_map_bytes,
                    vram_max_limit_bytes=0,
                    effective_limit_bytes=0,
                    excess_bytes=0,
                    required_prune_count=0,
                    bytes_per_gaussian=bytes_per_gaussian,
                    utilization_fraction=0.0,
                    budget_mode=self.budget_mode,
                    map_max_limit_bytes=0,
                )
                self.history.append(status)
                return status

            low_target = int(round(target_limit * self.map_low_watermark_fraction))
            excess_map_bytes = max(0, predicted_map_bytes - low_target) if predicted_map_bytes > target_limit else 0
            excess_vram_bytes = 0
            if self.vram_limit_bytes is not None and self.vram_limit_bytes > 0:
                current_vram, predicted_vram, excess_vram_bytes, _ = self._compute_vram_excess_with_reclaim(
                    current_vram, map_bytes, incoming_bytes, predicted_map_bytes
                )
            excess_bytes = max(excess_map_bytes, excess_vram_bytes)
            should_prune = excess_bytes > 0
            required_prune_count = 0
            if should_prune and bytes_per_gaussian > 0:
                required_prune_count = int(math.ceil(excess_bytes / bytes_per_gaussian))
                if current_gaussian_count > 1:
                    if excess_map_bytes >= excess_vram_bytes:
                        max_prunable = current_gaussian_count - 1
                    elif self.vram_limit_bytes and self.vram_limit_bytes >= 256 * (1024 ** 2) and current_gaussian_count > self.min_map_survivors:
                        max_prunable = current_gaussian_count - self.min_map_survivors
                    else:
                        max_prunable = current_gaussian_count - 1
                    required_prune_count = min(required_prune_count, max(0, max_prunable))
                    if required_prune_count == 0:
                        should_prune = False

            utilization = float(map_bytes) / float(target_limit)
            status = MemoryControllerStatus(
                should_prune=should_prune,
                current_vram_bytes=current_vram,
                map_gaussian_bytes=map_bytes,
                incoming_gaussians_count=incoming_gaussians_count,
                incoming_bytes=incoming_bytes,
                predicted_vram_bytes=predicted_vram,
                predicted_map_bytes=predicted_map_bytes,
                vram_max_limit_bytes=self.vram_limit_bytes if (self.vram_limit_bytes is not None and self.vram_limit_bytes > 0) else target_limit,
                effective_limit_bytes=target_limit,
                excess_bytes=excess_bytes,
                required_prune_count=required_prune_count,
                bytes_per_gaussian=bytes_per_gaussian,
                utilization_fraction=utilization,
                budget_mode=self.budget_mode,
                map_max_limit_bytes=target_limit,
            )
            self.history.append(status)
            return status

        # 2. Full Process VRAM Mode (if no limit configured, never prune)
        if self.vram_limit_bytes is None or self.vram_limit_bytes <= 0:
            status = MemoryControllerStatus(
                should_prune=False,
                current_vram_bytes=current_vram,
                map_gaussian_bytes=map_bytes,
                incoming_gaussians_count=incoming_gaussians_count,
                incoming_bytes=incoming_bytes,
                predicted_vram_bytes=predicted_vram,
                predicted_map_bytes=predicted_map_bytes,
                vram_max_limit_bytes=0,
                effective_limit_bytes=0,
                excess_bytes=0,
                required_prune_count=0,
                bytes_per_gaussian=bytes_per_gaussian,
                utilization_fraction=0.0,
                budget_mode=self.budget_mode,
                map_max_limit_bytes=0,
            )
            self.history.append(status)
            return status

        current_vram, predicted_vram, excess_bytes, effective_vram_limit = self._compute_vram_excess_with_reclaim(
            current_vram, map_bytes, incoming_bytes, predicted_map_bytes
        )

        should_prune = excess_bytes > 0

        required_prune_count = 0
        if should_prune and bytes_per_gaussian > 0:
            required_prune_count = int(math.ceil(excess_bytes / bytes_per_gaussian))
            if current_gaussian_count > 1:
                # For real SLAM limits (>= 256 MB), enforce a safe map survivor floor so
                # fixed CUDA context/autograd allocations cannot wipe out the map to 100 points.
                if self.vram_limit_bytes >= 256 * (1024 ** 2) and current_gaussian_count > self.min_map_survivors:
                    max_prunable = current_gaussian_count - self.min_map_survivors
                else:
                    max_prunable = current_gaussian_count - 1
                required_prune_count = min(required_prune_count, max(0, max_prunable))
                if required_prune_count == 0:
                    should_prune = False

        utilization = float(current_vram) / float(self.vram_limit_bytes)
        status = MemoryControllerStatus(
            should_prune=should_prune,
            current_vram_bytes=current_vram,
            map_gaussian_bytes=map_bytes,
            incoming_gaussians_count=incoming_gaussians_count,
            incoming_bytes=incoming_bytes,
            predicted_vram_bytes=predicted_vram,
            predicted_map_bytes=predicted_map_bytes,
            vram_max_limit_bytes=self.vram_limit_bytes,
            effective_limit_bytes=effective_vram_limit,
            excess_bytes=excess_bytes,
            required_prune_count=required_prune_count,
            bytes_per_gaussian=bytes_per_gaussian,
            utilization_fraction=utilization,
            budget_mode=self.budget_mode,
            map_max_limit_bytes=0,
        )
        self.history.append(status)
        return status

