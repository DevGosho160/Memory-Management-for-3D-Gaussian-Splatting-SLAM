import random
import time
import json
import os
import sys

import numpy as np
import open3d as o3d
import torch
import torch.multiprocessing as mp
from tqdm import tqdm
from project_utils.budget_controller import RowBudgetController, BudgetInfeasible
from project_utils.retention_policy import rank_rows, protected_rows

from project_utils.map_pruning import prune_by_opacity
from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.scene.gaussian_model import GaussianModel
from gaussian_splatting.utils.loss_utils import l1_loss, ssim
from utils.logging_utils import Log
from utils.multiprocessing_utils import clone_obj
from utils.pose_utils import update_pose
from utils.run_telemetry import RunTelemetry
from utils.slam_utils import get_loss_mapping


class BackEnd(mp.Process):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gaussians = None
        self.pipeline_params = None
        self.opt_params = None
        self.background = None
        self.cameras_extent = None
        self.frontend_queue = None
        self.backend_queue = None
        self.live_mode = False

        self.pause = False
        self.device = "cuda"
        self.dtype = torch.float32
        self.monocular = config["Training"]["monocular"]
        self.iteration_count = 0
        self.last_sent = 0
        self.occ_aware_visibility = {}
        self.viewpoints = {}
        self.current_window = []
        self.initialized = not self.monocular
        self.keyframe_optimizers = None
        self._snapshot_kf_counter = 0
        self._logged_snapshot_frames = set()
        self.telemetry = None
        self.frame_idx = None
        self.retention = None
        self.policy_times_ms = []
        self.retention_diagnostic_file = None
        self.surrogate_snapshot_enabled = False
        self.surrogate_snapshot_cfg = {}
        self.snapshot_pruner = None
        self._snapshot_kf_counter = 0
        self._logged_snapshot_frames = set()

    def record_telemetry(self, event, **kwargs):
        if self.telemetry is not None:
            if self.retention is not None:
                kwargs.setdefault("row_ceiling", self.retention.maximum)
                kwargs.setdefault("row_violation", self.retention.violations)
            self.telemetry.record(
                event, self.gaussians, frame_idx=self.frame_idx,
                iteration=self.iteration_count,
                retained_keyframes=len(self.viewpoints),
                window_keyframes=len(self.current_window), **kwargs
            )

    def set_hyperparams(self):
        self.save_results = self.config["Results"]["save_results"]

        self.init_itr_num = self.config["Training"]["init_itr_num"]
        self.init_gaussian_update = self.config["Training"]["init_gaussian_update"]
        self.init_gaussian_reset = self.config["Training"]["init_gaussian_reset"]
        self.init_gaussian_th = self.config["Training"]["init_gaussian_th"]
        self.init_gaussian_extent = (
            self.cameras_extent * self.config["Training"]["init_gaussian_extent"]
        )
        self.mapping_itr_num = self.config["Training"]["mapping_itr_num"]
        self.gaussian_update_every = self.config["Training"]["gaussian_update_every"]
        self.gaussian_update_offset = self.config["Training"]["gaussian_update_offset"]
        self.gaussian_th = self.config["Training"]["gaussian_th"]
        self.gaussian_extent = (
            self.cameras_extent * self.config["Training"]["gaussian_extent"]
        )
        self.gaussian_reset = self.config["Training"]["gaussian_reset"]
        self.size_threshold = self.config["Training"]["size_threshold"]
        self.window_size = self.config["Training"]["window_size"]
        self.single_thread = (
            self.config["Dataset"]["single_thread"]
            if "single_thread" in self.config["Dataset"]
            else False
        )
        self.opacity_prune_threshold = self.config.get("Experiment", {}).get(
            "opacity_prune_threshold"
        )
        self.retention_config = self.config.get("Retention", {})
        self.retention = None

        self.disable_memory_management = (
            self.config.get("disable_memory_management", False)
            or self.config.get("MemoryManagement", {}).get("disabled", False)
            or (self.config.get("MemoryManagement", {}).get("mode", "") == "none")
        )

        mm_cfg = self.config.get("MemoryManagement", {})
        mm_mode = str(mm_cfg.get("mode", "")).lower()
        self.use_custom_mm = (
            mm_mode in ("custom", "mlp")
            or self.config.get("use_custom_memory_controller", False)
        )
        self.optimize_memory_transport = (
            (self.use_custom_mm and not self.disable_memory_management)
            or self.config.get("optimize_memory_transport", False)
        )
        vram_limit_gb = (
            mm_cfg.get("vram_limit_gb")
            or self.retention_config.get("memory_limit_gb")
            or self.config.get("vram_limit_gb")
        )
        map_limit_mb = mm_cfg.get("map_limit_mb") or self.config.get("map_limit_mb")
        map_limit_scale = mm_cfg.get("map_limit_scale")
        if map_limit_scale is None:
            map_limit_scale = self.config.get("map_limit_scale")
        min_map_limit_mbits = mm_cfg.get("min_map_limit_mbits")
        if min_map_limit_mbits is None:
            min_map_limit_mbits = self.config.get("min_map_limit_mbits")
        base_overhead_mb = mm_cfg.get("base_overhead_mb")
        if base_overhead_mb is None:
            base_overhead_mb = self.config.get("base_overhead_mb")
        map_low_watermark = mm_cfg.get("map_low_watermark_fraction")
        if map_low_watermark is None:
            map_low_watermark = self.config.get("map_low_watermark_fraction")
        self.custom_min_opacity = float(mm_cfg.get("min_opacity_threshold", 0.1))
        self.custom_densify_min_opacity = float(mm_cfg.get("densify_min_opacity", 0.04))
        self.custom_min_opacity_age_frames = int(mm_cfg.get("min_opacity_age_frames", 50))

        if self.use_custom_mm and not self.disable_memory_management and (vram_limit_gb is not None or map_limit_mb is not None):
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from system.common import (
                BitwiseMemoryController,
                MultiHeuristicPruner,
                load_distilled_mlp,
                DEFAULT_MAP_LIMIT_SCALE,
                DEFAULT_MIN_MAP_LIMIT_MBITS,
                DEFAULT_BASE_VRAM_OVERHEAD_MB,
                DEFAULT_MAP_LOW_WATERMARK_FRACTION,
            )
            default_headroom = 0.22
            eff_scale = DEFAULT_MAP_LIMIT_SCALE if map_limit_scale is None else float(map_limit_scale)
            eff_min_mbits = DEFAULT_MIN_MAP_LIMIT_MBITS if min_map_limit_mbits is None else float(min_map_limit_mbits)
            eff_overhead_mb = DEFAULT_BASE_VRAM_OVERHEAD_MB if base_overhead_mb is None else float(base_overhead_mb)
            eff_low_wm = DEFAULT_MAP_LOW_WATERMARK_FRACTION if map_low_watermark is None else float(map_low_watermark)
            self.bitwise_controller = BitwiseMemoryController(
                vram_limit_gb=float(vram_limit_gb) if vram_limit_gb is not None else None,
                map_limit_mb=float(map_limit_mb) if map_limit_mb is not None else None,
                map_limit_scale=eff_scale,
                min_map_limit_mbits=eff_min_mbits,
                base_overhead_mb=eff_overhead_mb,
                map_low_watermark_fraction=eff_low_wm,
                budget_mode=mm_cfg.get("budget_mode", "auto"),
                headroom_fraction=mm_cfg.get("headroom_fraction", default_headroom),
                min_map_survivors=mm_cfg.get("min_map_survivors", 2000),
            )
            weights = mm_cfg.get("heuristic_weights", {
                "opacity": 0.041683, "visibility": 0.094368, "voxel_grid": 0.038588,
                "volume_based": 0.117839, "tracking_history": 0.563273, "det_random": 0.000747,
                "gaussian_size": 0.143501,
            })
            mlp_model = None
            if mm_mode == "mlp":
                mlp_path = mm_cfg.get("mlp_model_path") or os.path.join(repo_root, "models", "distilled_pruner_mlp.pt")
                mlp_model, _ = load_distilled_mlp(mlp_path, device="cpu")
                print(f"[BackEnd] Loaded distilled 2-layer MLP pruner: {mlp_path}", flush=True)
            self.multi_heuristic_pruner = MultiHeuristicPruner(
                weights=weights,
                voxel_size=mm_cfg.get("voxel_size", 0.05),
                tracking_window_frames=mm_cfg.get("tracking_window_frames", 20),
                seed=self.config.get("Experiment", {}).get("seed", 42),
                mlp_model=mlp_model,
            )
        else:
            self.bitwise_controller = None
            self.multi_heuristic_pruner = None

        self.surrogate_snapshot_cfg = self.config.get("SurrogateSnapshot", {})
        self.surrogate_snapshot_enabled = bool(self.surrogate_snapshot_cfg.get("enabled", False))
        if self.surrogate_snapshot_enabled:
            if self.multi_heuristic_pruner is not None:
                self.snapshot_pruner = self.multi_heuristic_pruner
            else:
                repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
                if repo_root not in sys.path:
                    sys.path.insert(0, repo_root)
                from system.common import MultiHeuristicPruner
                self.snapshot_pruner = MultiHeuristicPruner(
                    weights=mm_cfg.get("heuristic_weights"),
                    voxel_size=mm_cfg.get("voxel_size", 0.05),
                    tracking_window_frames=mm_cfg.get("tracking_window_frames", 20),
                    seed=self.config.get("Experiment", {}).get("seed", 42),
                )
        else:
            self.snapshot_pruner = None

    def _retention_inputs(self):
        model = self.gaussians
        n = model.get_xyz.shape[0]
        opacity = model.get_opacity.detach().flatten().cpu().numpy()
        masks = [self.occ_aware_visibility[k].detach().bool().cpu().numpy()
                 for k in self.current_window
                 if k in self.occ_aware_visibility and
                 len(self.occ_aware_visibility[k]) == n]
        if masks:
            window_fraction = np.mean(np.stack(masks), axis=0)
        else:
            window_fraction = np.zeros(n)
        meta = model.metadata
        protected = protected_rows(
            meta.gaussian_id.numpy(), opacity, model.unique_kfIDs.numpy(),
            model.get_xyz.detach().cpu().numpy(), masks,
            meta.tracking_ema.numpy(),
            cell_m=self.retention_config.get("spatial_cell_m", .5),
            cell_min=self.retention_config.get("spatial_min_rows", 2),
            origin_min=self.retention_config.get("origin_min_rows", 64),
            view_min=self.retention_config.get("window_view_min_rows", 128),
        ) if self.retention_config.get("protect_support", True) else np.zeros(n, bool)
        order = rank_rows(
            self.retention_config["policy"], meta.gaussian_id.numpy(), opacity,
            meta.last_seen_frame.numpy(), meta.lineage_birth_frame.numpy(),
            meta.tracking_ema.numpy(), window_fraction, self.frame_idx,
            meta.probation_until_kf_event.numpy() > meta.kf_event_index,
            seed=self.config.get("Experiment", {}).get("seed", 0),
            use_tracking_history=self.retention_config.get("use_tracking_history", True),
            half_life=self.retention_config.get("visibility_half_life_frames", 20))
        if self.retention_config.get("event_diagnostics", False):
            self._retention_diagnostic_state = dict(
                ids=meta.gaussian_id.numpy(), opacity=opacity,
                origins=model.unique_kfIDs.numpy(),
                xyz=model.get_xyz.detach().cpu().numpy(),
                last_seen=meta.last_seen_frame.numpy(),
                tracking=meta.tracking_ema.numpy(), window=window_fraction,
                probation=meta.probation_until_kf_event.numpy() > meta.kf_event_index,
                order=order)
        return order, protected

    def _record_retention_decision(self, event, plan, protected, growth, elapsed):
        """Optional CPU summary; performed after policy timing and before the next mutation."""
        if not self.retention_config.get("event_diagnostics", False):
            return
        state = self._retention_diagnostic_state
        n = len(plan.keep)
        seen = state["last_seen"] >= 0
        recency = np.zeros(n, dtype=np.float64)
        recency[seen] = np.exp2(-np.maximum(0, self.frame_idx - state["last_seen"][seen]) /
                                 self.retention_config.get("visibility_half_life_frames", 20))
        recency[state["probation"] & ~seen] = 1.0
        components = dict(T=state["tracking"], W=state["window"],
                          R=recency, O=state["opacity"])
        quantiles = [0, .1, .25, .5, .75, .9, 1]
        def distribution(values):
            values = np.asarray(values)
            return dict(zip(("min", "p10", "p25", "median", "p75", "p90", "max"),
                            np.quantile(values, quantiles).tolist())) if len(values) else {}
        correlations = {}
        names = list(components)
        for i, left in enumerate(names):
            for right in names[i+1:]:
                a, b = components[left], components[right]
                correlations[f"{left}_{right}"] = (float(np.corrcoef(a, b)[0, 1])
                    if n > 1 and np.std(a) > 0 and np.std(b) > 0 else None)
        selected = plan.keep
        origin, origin_counts = np.unique(state["origins"][selected], return_counts=True)
        cells = np.floor(state["xyz"][selected] /
                         self.retention_config.get("spatial_cell_m", .5)).astype(np.int64)
        unique_cells, cell_counts = np.unique(cells, axis=0, return_counts=True)
        record = dict(event=event, frame=self.frame_idx, iteration=self.iteration_count,
                      map_version=self.gaussians.metadata.map_version,
                      candidate_count=n, protected_count=plan.protected_count,
                      selected_count=int(selected.sum()), rejected_growth=growth-plan.admitted_growth,
                      admitted_growth=plan.admitted_growth, policy_decision_ms=elapsed,
                      component_distributions={key: distribution(value) for key, value in components.items()},
                      component_correlations=correlations,
                      nonzero_T_fraction=float(np.mean(components["T"] != 0)) if n else 0,
                      T_quantiles=distribution(components["T"]),
                      last_seen_quantiles=distribution(state["last_seen"]),
                      retained_origin_keyframes=dict(zip(map(str, origin.tolist()), origin_counts.tolist())),
                      retained_spatial_cells={",".join(map(str, cell)): int(count)
                                              for cell, count in zip(unique_cells.tolist(), cell_counts.tolist())})
        self.retention_diagnostic_file.write(json.dumps(record, allow_nan=False) + "\n")

    def _apply_row_plan(self, plan):
        if not np.all(plan.keep):
            keep = torch.from_numpy(plan.keep).to("cuda")
            self.gaussians.prune_points(~keep)
            self.occ_aware_visibility = {
                key: value[keep] for key, value in self.occ_aware_visibility.items()
                if len(value) == len(keep)}
        self.retention.observe(self.gaussians.get_xyz.shape[0])

    def _candidate_admission(self, xyz):
        started = time.perf_counter()
        count = len(xyz)
        old = self.gaussians.get_xyz.shape[0]
        order, protected = self._retention_inputs()
        plan = self.retention.plan(old, count, order, protected)
        self._apply_row_plan(plan)
        admitted = plan.admitted_growth
        if admitted == count:
            indices = np.arange(count)
        else:
            # Deterministic spatial round-robin; original candidate order breaks ties.
            cells = np.floor(xyz / self.retention_config.get("spatial_cell_m", .5)).astype(np.int64)
            groups = {}
            for i, cell in enumerate(cells):
                groups.setdefault(tuple(cell), []).append(i)
            indices = []
            depth = 0
            while len(indices) < admitted:
                for group in groups.values():
                    if depth < len(group):
                        indices.append(group[depth])
                        if len(indices) == admitted:
                            break
                depth += 1
            indices = np.asarray(indices, dtype=np.int64)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        self.policy_times_ms.append(elapsed)
        self.record_telemetry("retention_insert_plan", count_before=old,
                              count_after=self.gaussians.get_xyz.shape[0],
                              attempted_growth=count, admitted_growth=admitted,
                              rejected_growth=count-admitted, policy_wall_ms=elapsed,
                              protected_rows=plan.protected_count)
        self._record_retention_decision("insert", plan, protected, count, elapsed)
        return indices

    def _densify_admission(self, grads, clone_mask, split_mask):
        started = time.perf_counter()
        model = self.gaussians
        n = model.get_xyz.shape[0]
        ids = model.metadata.gaussian_id.numpy()
        gradient = grads.detach().flatten().cpu().numpy()
        clone = clone_mask.detach().cpu().numpy()
        split = split_mask.detach().cpu().numpy()
        candidates = [(i, 2 if split[i] else 1) for i in range(n)
                      if clone[i] or split[i]]
        candidates.sort(key=lambda item: (-gradient[item[0]], int(ids[item[0]])))
        gross_cap = max(0, int(self.retention_config.get(
            "max_densify_gross_fraction", .05) * self.retention.maximum))
        selected = []
        gross = 0
        for index, cost in candidates:
            if gross + cost > gross_cap:
                break
            selected.append((index, cost))
            gross += cost
        order, protected = self._retention_inputs()
        for index, _ in selected:
            protected[index] = True
        plan = self.retention.plan(n, gross, order, protected,
                                   atomic_costs=[cost for _, cost in selected])
        total_attempted = 2 * int(split.sum()) + int(clone.sum())
        self.retention.attempted_growth += total_attempted - gross
        self.retention.rejected_growth += total_attempted - gross
        accepted = []
        used = 0
        for index, cost in selected:
            if used + cost > plan.admitted_growth:
                break
            accepted.append((int(ids[index]), cost))
            used += cost
        self._apply_row_plan(plan)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        self.policy_times_ms.append(elapsed)
        self.record_telemetry("retention_densify_plan", count_before=n,
                              count_after=model.get_xyz.shape[0],
                              attempted_growth=total_attempted,
                              admitted_growth=used,
                              rejected_growth=total_attempted-used,
                              protected_rows=plan.protected_count,
                              policy_wall_ms=elapsed)
        self._record_retention_decision("densify", plan, protected, total_attempted, elapsed)
        return ([value for value, cost in accepted if cost == 1],
                [value for value, cost in accepted if cost == 2])

    def _build_pruner_context(self, frame_idx: int, status=None) -> dict:
        """Builds normalized memory fullness and trajectory context features for neural pruners."""
        import math
        n = int(self.gaussians.get_xyz.shape[0]) if (self.gaussians is not None and self.gaussians.get_xyz is not None) else 0
        mem_fullness = 0.5
        if status is not None:
            mode = getattr(
                status,
                "budget_mode",
                getattr(self.bitwise_controller, "budget_mode", "vram") if self.bitwise_controller is not None else "vram",
            )
            map_lim = float(getattr(status, "map_max_limit_bytes", 0) or getattr(status, "effective_limit_bytes", 0))
            if mode == "map" and map_lim > 0:
                mem_fullness = float(status.predicted_map_bytes) / map_lim
            elif getattr(status, "vram_max_limit_bytes", 0) > 0:
                used = max(
                    float(status.current_vram_bytes),
                    float(getattr(status, "predicted_vram_bytes", status.predicted_map_bytes)),
                )
                mem_fullness = used / float(status.vram_max_limit_bytes)
        mem_fullness = min(1.5, max(0.0, float(mem_fullness)))
        map_size_norm = min(1.5, max(0.0, math.log1p(max(0, n)) / math.log1p(250_000.0)))
        traj_progress = min(1.5, max(0.0, math.log1p(max(0, int(frame_idx))) / math.log1p(3000.0)))
        return {
            "memory_fullness": mem_fullness,
            "map_size_norm": map_size_norm,
            "trajectory_progress": traj_progress,
        }

    def _prune_stale_low_opacity(self, frame_idx: int) -> None:
        """Periodically removes aged low-opacity floaters before the budget cliff so FPS stays high."""
        if (
            self.disable_memory_management
            or not self.use_custom_mm
            or self.multi_heuristic_pruner is None
            or self.gaussians is None
            or self.gaussians.get_xyz is None
            or self.gaussians.get_xyz.shape[0] <= 1
        ):
            return
        min_op_th = float(getattr(self, "custom_min_opacity", 0.1))
        min_age = int(getattr(self, "custom_min_opacity_age_frames", 50))
        if min_op_th <= 0.0 or min_age < 0:
            return
        meta = getattr(self.gaussians, "metadata", None)
        created = getattr(meta, "row_created_frame", None) if meta is not None else None
        if created is None or created.numel() != self.gaussians.get_xyz.shape[0]:
            return
        op_mask = self.multi_heuristic_pruner.compute_min_opacity_mask(self.gaussians, min_opacity=min_op_th)
        if not op_mask.any():
            return
        age_ok = (int(frame_idx) - created) >= min_age
        prune_mask = op_mask & age_ok.to(op_mask.device)
        n_total = int(self.gaussians.get_xyz.shape[0])
        if int(prune_mask.sum().item()) >= n_total:
            prune_mask[torch.argmax(self.gaussians.get_opacity.reshape(-1))] = False
        if prune_mask.any():
            before = n_total
            self.gaussians.prune_points(prune_mask)
            keep = ~prune_mask
            self.occ_aware_visibility = {
                k: v[keep] for k, v in self.occ_aware_visibility.items() if len(v) == len(keep)
            }
            self.record_telemetry(
                "custom_stale_opacity_prune",
                count_before=before,
                count_after=int(self.gaussians.get_xyz.shape[0]),
            )
            self.save_pruning_summary()

    def _enforce_bitwise_vram_budget(
        self,
        frame_idx: int,
        incoming_count: int = 0,
        reason: str = "post_map_threshold",
        log_prefix: str = "[BitwiseController Post-Map]",
    ) -> None:
        """Runs BitwiseMemoryController check + <min_opacity pre-filter + multi-heuristic/MLP pruning."""
        if (
            self.disable_memory_management
            or self.bitwise_controller is None
            or self.multi_heuristic_pruner is None
            or self.gaussians is None
            or self.gaussians.get_xyz is None
            or self.gaussians.get_xyz.shape[0] == 0
        ):
            return

        status = self.bitwise_controller.check_keyframe(
            self.gaussians,
            incoming_gaussians_count=incoming_count,
            current_gaussian_count=self.gaussians.get_xyz.shape[0],
        )
        if not (status.should_prune and status.required_prune_count > 0):
            return

        t_policy_start = time.perf_counter()

        # Phase 1: When the map crosses the threshold, automatically prune Gaussians
        # with opacity < custom_min_opacity (0.1) BEFORE passing data to the models.
        min_opacity_th = float(getattr(self, "custom_min_opacity", 0.1))
        if min_opacity_th > 0.0:
            op_mask = self.multi_heuristic_pruner.compute_min_opacity_mask(
                self.gaussians, min_opacity=min_opacity_th
            )
            op_pruned = int(op_mask.sum().item())
            if op_pruned > 0:
                count_before_op = int(self.gaussians.get_xyz.shape[0])
                self.gaussians.prune_points(op_mask)
                keep_op = ~op_mask
                self.occ_aware_visibility = {
                    k: v[keep_op] for k, v in self.occ_aware_visibility.items() if len(v) == len(keep_op)
                }
                count_after_op = int(self.gaussians.get_xyz.shape[0])
                self.record_telemetry(
                    "custom_min_opacity_prune",
                    count_before=count_before_op,
                    count_after=count_after_op,
                    policy_wall_ms=(time.perf_counter() - t_policy_start) * 1000.0,
                )
                # Phase 2: Re-measure map bit/byte size after min-opacity pruning.
                status = self.bitwise_controller.check_keyframe(
                    self.gaussians,
                    incoming_gaussians_count=incoming_count,
                    current_gaussian_count=count_after_op,
                )
                print(
                    f"{log_prefix} Frame {frame_idx}: auto-pruned {op_pruned} Gaussians "
                    f"(opacity < {min_opacity_th:.2f}) before scoring; remaining {count_after_op} "
                    f"({status.map_gaussian_bytes * 8 / 1e6:.2f} Mbits).",
                    flush=True,
                )
            del op_mask

        # Phase 3: Only pass surviving Gaussians to linear/MLP models if still over budget.
        if status.should_prune and status.required_prune_count > 0:
            if incoming_count > 0:
                print(
                    f"{log_prefix} Frame {frame_idx}: map ({status.map_gaussian_bytes / 1024**2:.2f} MB) + "
                    f"incoming ({status.incoming_bytes / 1024**2:.2f} MB) = "
                    f"{status.predicted_map_bytes / 1024**2:.2f} MB (VRAM {status.current_vram_bytes / 1024**2:.1f} MB). "
                    f"Pruning {status.required_prune_count} weak Gaussians until within limit...",
                    flush=True,
                )
            else:
                print(
                    f"{log_prefix} map ({status.map_gaussian_bytes / 1024**2:.2f} MB) "
                    f"/ VRAM ({status.current_vram_bytes / 1024**2:.1f} MB) > limit. "
                    f"Pruning {status.required_prune_count} weak Gaussians until within limit...",
                    flush=True,
                )

            count_before_model = int(self.gaussians.get_xyz.shape[0])
            scores = self.multi_heuristic_pruner.compute_all_scores(
                self.gaussians, current_frame=frame_idx, scene_radius=self.cameras_extent
            )
            if self.surrogate_snapshot_enabled:
                self.log_surrogate_snapshot(
                    frame_idx, reason=reason, precomputed_scores=scores
                )
            ctx = self._build_pruner_context(frame_idx, status)
            composite = self.multi_heuristic_pruner.compute_composite_score(scores, context_features=ctx)
            min_keep = (
                self.bitwise_controller.min_map_survivors
                if (
                    self.bitwise_controller.budget_mode != "map"
                    and self.gaussians.get_xyz.shape[0] > self.bitwise_controller.min_map_survivors
                )
                else 100
            )
            prune_mask = self.multi_heuristic_pruner.select_gaussians_to_prune(
                composite, status.required_prune_count, min_survivors=min_keep
            )
            if prune_mask.any():
                self.gaussians.prune_points(prune_mask)
                keep = ~prune_mask
                self.occ_aware_visibility = {
                    k: v[keep] for k, v in self.occ_aware_visibility.items() if len(v) == len(keep)
                }
                count_after_model = int(self.gaussians.get_xyz.shape[0])
                self.record_telemetry(
                    "custom_memory_prune",
                    count_before=count_before_model,
                    count_after=count_after_model,
                    policy_wall_ms=(time.perf_counter() - t_policy_start) * 1000.0,
                )
            del scores, composite, prune_mask

        if torch.cuda.is_available():
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            torch.cuda.empty_cache()
        self.save_pruning_summary()
        print(f"{log_prefix} Pruned. Remaining: {self.gaussians.get_xyz.shape[0]} Gaussians.", flush=True)

    def add_next_kf(self, frame_idx, viewpoint, init=False, scale=2.0, depth_map=None):
        if not self.disable_memory_management and self.bitwise_controller is not None and not init:
            incoming_count = 3000
            if depth_map is not None:
                try:
                    ds = self.config["Dataset"].get("pcd_downsample", 128)
                    incoming_count = max(500, int((depth_map > 0).sum() // ds))
                except Exception:
                    pass
            self._enforce_bitwise_vram_budget(
                frame_idx,
                incoming_count=incoming_count,
                reason="threshold_pre_prune",
                log_prefix="[BitwiseController]",
            )

        before = self.gaussians.get_xyz.shape[0]
        self.gaussians.current_frame = frame_idx
        if self.retention is not None and not self.disable_memory_management:
            self.gaussians.candidate_admission_callback = self._candidate_admission
        self.gaussians.extend_from_pcd_seq(
            viewpoint, kf_id=frame_idx, init=init, scale=scale, depthmap=depth_map
        )
        self.gaussians.candidate_admission_callback = None
        if self.retention is not None and not self.disable_memory_management:
            self.retention.observe(self.gaussians.get_xyz.shape[0])
        self.record_telemetry("keyframe_insert", count_before=before,
                              count_after=self.gaussians.get_xyz.shape[0])

    def reset(self):
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.viewpoints = {}
        self.current_window = []
        self.initialized = not self.monocular
        self.keyframe_optimizers = None
        self._snapshot_kf_counter = 0
        self._logged_snapshot_frames = set()

        # remove all gaussians
        self.gaussians.prune_points(self.gaussians.unique_kfIDs >= 0)
        self.gaussians.cumulative_pruned_count = 0
        self.gaussians.cumulative_pruned_bytes = 0
        if self.multi_heuristic_pruner is not None:
            self.multi_heuristic_pruner.reset_history()
        if self.snapshot_pruner is not None and self.snapshot_pruner is not self.multi_heuristic_pruner:
            self.snapshot_pruner.reset_history()
        if self.retention is not None:
            self.gaussians.row_limit = self.retention.maximum
            self.gaussians.densify_admission_callback = self._densify_admission
        # remove everything from the queues (non-blocking)
        while not self.backend_queue.empty():
            try:
                self.backend_queue.get_nowait()
            except Exception:
                break

    def _sync_visibility_and_tracking_history(self, frame_idx: int):
        """Updates Gaussian observation counts (n_obs) and recent tracking history without altering map state."""
        if self.gaussians is None or self.gaussians.get_xyz is None:
            return
        n = int(self.gaussians.get_xyz.shape[0])
        if n == 0:
            return

        if self.occ_aware_visibility:
            if not hasattr(self.gaussians, "n_obs") or self.gaussians.n_obs.numel() != n:
                self.gaussians.n_obs = torch.zeros(n, dtype=torch.int32)
            else:
                self.gaussians.n_obs.fill_(0)
            for _, vis in self.occ_aware_visibility.items():
                if vis.numel() == n:
                    self.gaussians.n_obs += vis.detach().cpu().to(torch.int32)

        pruner = self.multi_heuristic_pruner or self.snapshot_pruner
        if pruner is not None and frame_idx is not None:
            vis = self.occ_aware_visibility.get(frame_idx)
            if vis is None and self.current_window:
                vis = self.occ_aware_visibility.get(self.current_window[0])
            if vis is not None and vis.numel() == n:
                meta = getattr(self.gaussians, "metadata", None)
                if meta is not None and hasattr(meta, "gaussian_id") and meta.gaussian_id.numel() == n:
                    ids_all = meta.gaussian_id
                else:
                    ids_all = torch.arange(n, dtype=torch.int64)
                vis_mask = (vis.detach().cpu() > 0)
                if vis_mask.any():
                    pruner.record_tracking_hit(ids_all[vis_mask], int(frame_idx))

    def log_surrogate_snapshot(self, frame_idx: int, reason: str = "checkpoint", precomputed_scores=None):
        """Dumps heuristic matrix X in R^{N x 7} and first-order Taylor opacity sensitivity y_i."""
        if not self.surrogate_snapshot_enabled or self.gaussians is None or self.gaussians.get_xyz is None:
            return
        if frame_idx in self._logged_snapshot_frames:
            return
        n = int(self.gaussians.get_xyz.shape[0])
        if n == 0 or len(self.current_window) == 0:
            return

        out_dir = self.surrogate_snapshot_cfg.get("output_dir") or self.config.get("Results", {}).get("save_dir")
        if not out_dir:
            return

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from system.common.surrogate_trainer import (
            compute_taylor_opacity_sensitivity,
            save_surrogate_snapshot,
        )

        self._sync_visibility_and_tracking_history(frame_idx)
        pruner = self.snapshot_pruner or self.multi_heuristic_pruner
        if pruner is None:
            return

        t0 = time.perf_counter()
        if precomputed_scores is not None:
            scores = precomputed_scores
        else:
            scores = pruner.compute_all_scores(
                self.gaussians, current_frame=int(frame_idx), scene_radius=self.cameras_extent or 5.0
            )

        window_vps = [self.viewpoints[kf] for kf in self.current_window if kf in self.viewpoints]
        taylor_y = compute_taylor_opacity_sensitivity(
            gaussians=self.gaussians,
            viewpoints=window_vps,
            render_fn=render,
            loss_fn=get_loss_mapping,
            config=self.config,
            pipeline_params=self.pipeline_params,
            background=self.background,
        )

        seg_name = self.surrogate_snapshot_cfg.get("segment_name", "full")
        ds_name = self.surrogate_snapshot_cfg.get("dataset_name", "tum")
        snap_name = f"snapshot_{seg_name}_kf{int(frame_idx):05d}.pt"
        snap_path = os.path.join(out_dir, snap_name)
        vram_mb = (torch.cuda.memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        mm_cfg = self.config.get("MemoryManagement", {})
        vram_lim_gb = mm_cfg.get("vram_limit_gb") or self.config.get("vram_limit_gb")
        map_lim_mb = mm_cfg.get("map_limit_mb") or self.config.get("map_limit_mb")
        mem_fullness = None
        if vram_lim_gb is not None and float(vram_lim_gb) > 0:
            mem_fullness = round(min(1.5, float(vram_mb) / (float(vram_lim_gb) * 1024.0)), 6)

        save_surrogate_snapshot(
            output_path=snap_path,
            scores_dict=scores,
            taylor_importance=taylor_y,
            metadata={
                "dataset": ds_name,
                "segment_name": seg_name,
                "frame_idx": int(frame_idx),
                "reason": reason,
                "num_gaussians": n,
                "window_size": len(window_vps),
                "vram_allocated_mb": round(float(vram_mb), 2),
                "vram_limit_gb": float(vram_lim_gb) if vram_lim_gb is not None else None,
                "map_limit_mb": float(map_lim_mb) if map_lim_mb is not None else None,
                "memory_fullness": mem_fullness,
                "snapshot_overhead_s": round(time.perf_counter() - t0, 4),
            },
        )
        self._logged_snapshot_frames.add(frame_idx)
        if precomputed_scores is None:
            del scores
        del taylor_y
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def save_pruning_summary(self):
        """Persists the cumulative count and memory size of pruned Gaussians to disk."""
        save_dir = getattr(self, "save_dir", None) or self.config.get("Results", {}).get("save_dir")
        if save_dir and hasattr(self, "gaussians") and self.gaussians is not None:
            try:
                os.makedirs(save_dir, exist_ok=True)
                p_count = getattr(self.gaussians, "cumulative_pruned_count", 0)
                p_bytes = getattr(self.gaussians, "cumulative_pruned_bytes", 0)
                p_mb = round(p_bytes / (1024 ** 2), 4)
                final_count = int(self.gaussians.get_xyz.shape[0]) if self.gaussians.get_xyz is not None else 0
                bytes_per_pt = int(self.gaussians.get_bytes_per_gaussian(include_optimizer=True)) if hasattr(self.gaussians, "get_bytes_per_gaussian") else 224
                final_map_bytes = final_count * bytes_per_pt
                final_map_bits = final_map_bytes * 8
                summary_file = os.path.join(save_dir, "pruning_summary.json")
                with open(summary_file, "w", encoding="utf-8") as f:
                    json.dump({
                        "pruned_gaussians_count": p_count,
                        "pruned_gaussians_bytes": p_bytes,
                        "pruned_size_mb": p_mb,
                        "final_gaussian_count": final_count,
                        "bytes_per_gaussian": bytes_per_pt,
                        "final_map_bytes": final_map_bytes,
                        "final_map_bits": final_map_bits,
                        "final_map_size_mb": round(final_map_bytes / (1024 ** 2), 4),
                    }, f, indent=2)
            except Exception:
                pass

    def initialize_map(self, cur_frame_idx, viewpoint):
        for mapping_iteration in range(self.init_itr_num):
            iteration_start = time.perf_counter()
            self.iteration_count += 1
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )
            loss_init = get_loss_mapping(
                self.config, image, depth, viewpoint, opacity, initialization=True
            )
            loss_init.backward()

            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )
                if mapping_iteration % self.init_gaussian_update == 0:
                    before = self.gaussians.get_xyz.shape[0]
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.init_gaussian_th,
                        self.init_gaussian_extent,
                        None,
                    )
                    self.record_telemetry("upstream_init_densify_prune",
                                          count_before=before,
                                          count_after=self.gaussians.get_xyz.shape[0])

                if (self.iteration_count == self.init_gaussian_reset or (
                    self.iteration_count == self.opt_params.densify_from_iter
                )) and not self.disable_memory_management:
                    self.gaussians.reset_opacity()

                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)

            self.record_telemetry("initialize_iteration",
                                  mapping_enqueue_ms=(time.perf_counter() - iteration_start) * 1000)

        self.occ_aware_visibility[cur_frame_idx] = (n_touched > 0).long()
        Log("Initialized map")
        return render_pkg

    def map(self, current_window, prune=False, iters=1):
        if len(current_window) == 0:
            return

        viewpoint_stack = [self.viewpoints[kf_idx] for kf_idx in current_window]
        random_viewpoint_stack = []
        frames_to_optimize = self.config["Training"]["pose_window"]

        current_window_set = set(current_window)
        for cam_idx, viewpoint in self.viewpoints.items():
            if cam_idx in current_window_set:
                continue
            random_viewpoint_stack.append(viewpoint)

        for _ in range(iters):
            iteration_start = time.perf_counter()
            self.iteration_count += 1
            self.last_sent += 1

            loss_mapping = 0
            viewspace_point_tensor_acm = []
            visibility_filter_acm = []
            radii_acm = []
            n_touched_acm = []

            keyframes_opt = []

            if not self.disable_memory_management:
                # Optimized bounded path: per-view backward pass with immediate gradient accumulation.
                # Releases activation tensors immediately, preventing activation graph bloat across 10 views.
                for cam_idx in range(len(current_window)):
                    viewpoint = viewpoint_stack[cam_idx]
                    keyframes_opt.append(viewpoint)
                    render_pkg = render(
                        viewpoint, self.gaussians, self.pipeline_params, self.background
                    )
                    image = render_pkg["render"]
                    viewspace_point_tensor = render_pkg["viewspace_points"]
                    visibility_filter = render_pkg["visibility_filter"]
                    radii = render_pkg["radii"]
                    depth = render_pkg["depth"]
                    opacity = render_pkg["opacity"]
                    n_touched = render_pkg["n_touched"]

                    loss_cam = get_loss_mapping(
                        self.config, image, depth, viewpoint, opacity
                    )
                    loss_cam.backward()
                    with torch.no_grad():
                        if viewspace_point_tensor.grad is not None:
                            self.gaussians.max_radii2D[visibility_filter] = torch.max(
                                self.gaussians.max_radii2D[visibility_filter],
                                radii[visibility_filter],
                            )
                            self.gaussians.add_densification_stats(
                                viewspace_point_tensor, visibility_filter
                            )
                    visibility_filter_acm.append(visibility_filter)
                    n_touched_acm.append(n_touched)

                random_cams = []
                for cam_idx in torch.randperm(len(random_viewpoint_stack))[:2]:
                    viewpoint = random_viewpoint_stack[cam_idx]
                    random_cams.append(viewpoint)
                    render_pkg = render(
                        viewpoint, self.gaussians, self.pipeline_params, self.background
                    )
                    image = render_pkg["render"]
                    viewspace_point_tensor = render_pkg["viewspace_points"]
                    visibility_filter = render_pkg["visibility_filter"]
                    radii = render_pkg["radii"]
                    depth = render_pkg["depth"]
                    opacity = render_pkg["opacity"]

                    loss_cam = get_loss_mapping(
                        self.config, image, depth, viewpoint, opacity
                    )
                    loss_cam.backward()
                    with torch.no_grad():
                        if viewspace_point_tensor.grad is not None:
                            self.gaussians.max_radii2D[visibility_filter] = torch.max(
                                self.gaussians.max_radii2D[visibility_filter],
                                radii[visibility_filter],
                            )
                            self.gaussians.add_densification_stats(
                                viewspace_point_tensor, visibility_filter
                            )
                    visibility_filter_acm.append(visibility_filter)

                scaling = self.gaussians.get_scaling
                isotropic_loss = 10 * torch.abs(scaling - scaling.mean(dim=1).view(-1, 1)).mean()
                isotropic_loss.backward()

            else:
                # Upstream unconstrained path: accumulate all 10 views into single autograd graph
                for cam_idx in range(len(current_window)):
                    viewpoint = viewpoint_stack[cam_idx]
                    keyframes_opt.append(viewpoint)
                    render_pkg = render(
                        viewpoint, self.gaussians, self.pipeline_params, self.background
                    )
                    (
                        image,
                        viewspace_point_tensor,
                        visibility_filter,
                        radii,
                        depth,
                        opacity,
                        n_touched,
                    ) = (
                        render_pkg["render"],
                        render_pkg["viewspace_points"],
                        render_pkg["visibility_filter"],
                        render_pkg["radii"],
                        render_pkg["depth"],
                        render_pkg["opacity"],
                        render_pkg["n_touched"],
                    )

                    loss_mapping += get_loss_mapping(
                        self.config, image, depth, viewpoint, opacity
                    )
                    viewspace_point_tensor_acm.append(viewspace_point_tensor)
                    visibility_filter_acm.append(visibility_filter)
                    radii_acm.append(radii)
                    n_touched_acm.append(n_touched)

                random_cams = []
                for cam_idx in torch.randperm(len(random_viewpoint_stack))[:2]:
                    viewpoint = random_viewpoint_stack[cam_idx]
                    random_cams.append(viewpoint)
                    render_pkg = render(
                        viewpoint, self.gaussians, self.pipeline_params, self.background
                    )
                    (
                        image,
                        viewspace_point_tensor,
                        visibility_filter,
                        radii,
                        depth,
                        opacity,
                        n_touched,
                    ) = (
                        render_pkg["render"],
                        render_pkg["viewspace_points"],
                        render_pkg["visibility_filter"],
                        render_pkg["radii"],
                        render_pkg["depth"],
                        render_pkg["opacity"],
                        render_pkg["n_touched"],
                    )
                    loss_mapping += get_loss_mapping(
                        self.config, image, depth, viewpoint, opacity
                    )
                    viewspace_point_tensor_acm.append(viewspace_point_tensor)
                    visibility_filter_acm.append(visibility_filter)
                    radii_acm.append(radii)

                scaling = self.gaussians.get_scaling
                isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
                loss_mapping += 10 * isotropic_loss.mean()
                loss_mapping.backward()

            # Offload random viewpoints back to CPU if memory constrained
            if self.bitwise_controller is not None or self.config.get("optimize_memory_transport", False):
                for vp in random_cams:
                    if hasattr(vp, "original_image") and isinstance(vp.original_image, torch.Tensor) and vp.original_image.is_cuda:
                        vp.original_image = vp.original_image.cpu()
            gaussian_split = False
            ## Deinsifying / Pruning Gaussians
            with torch.no_grad():
                self.occ_aware_visibility = {}
                for idx in range((len(current_window))):
                    kf_idx = current_window[idx]
                    n_touched = n_touched_acm[idx]
                    self.occ_aware_visibility[kf_idx] = (n_touched > 0).long()

                # # compute the visibility of the gaussians
                # # Only prune on the last iteration and when we have full window
                if prune and not self.disable_memory_management:
                    if len(current_window) == self.config["Training"]["window_size"]:
                        prune_mode = self.config["Training"]["prune_mode"]
                        prune_coviz = 3
                        self.gaussians.n_obs.fill_(0)
                        for window_idx, visibility in self.occ_aware_visibility.items():
                            self.gaussians.n_obs += visibility.cpu()
                        to_prune = None
                        if prune_mode == "odometry":
                            to_prune = self.gaussians.n_obs < 3
                            # make sure we don't split the gaussians, break here.
                        if prune_mode == "slam":
                            # only prune keyframes which are relatively new
                            sorted_window = sorted(current_window, reverse=True)
                            mask = self.gaussians.unique_kfIDs >= sorted_window[2]
                            if not self.initialized:
                                mask = self.gaussians.unique_kfIDs >= 0
                            to_prune = torch.logical_and(
                                self.gaussians.n_obs <= prune_coviz, mask
                            )
                        if to_prune is not None and self.monocular:
                            before = self.gaussians.get_xyz.shape[0]
                            self.gaussians.prune_points(to_prune.cuda())
                            self.record_telemetry("upstream_coviz_prune",
                                                  count_before=before,
                                                  count_after=self.gaussians.get_xyz.shape[0])
                            for idx in range((len(current_window))):
                                current_idx = current_window[idx]
                                self.occ_aware_visibility[current_idx] = (
                                    self.occ_aware_visibility[current_idx][~to_prune]
                                )
                        if not self.initialized:
                            self.initialized = True
                            Log("Initialized SLAM")
                        # # make sure we don't split the gaussians, break here.
                    self.record_telemetry("map_prune_iteration",
                                          mapping_enqueue_ms=(time.perf_counter() - iteration_start) * 1000)
                    return False

                if self.disable_memory_management:
                    for idx in range(len(viewspace_point_tensor_acm)):
                        self.gaussians.max_radii2D[visibility_filter_acm[idx]] = torch.max(
                            self.gaussians.max_radii2D[visibility_filter_acm[idx]],
                            radii_acm[idx][visibility_filter_acm[idx]],
                        )
                        self.gaussians.add_densification_stats(
                            viewspace_point_tensor_acm[idx], visibility_filter_acm[idx]
                        )

                update_gaussian = (
                    self.iteration_count % self.gaussian_update_every
                    == self.gaussian_update_offset
                )
                if update_gaussian:
                    before = self.gaussians.get_xyz.shape[0]
                    # Under custom/mlp modes, use a conservative maintenance floor (default 0.04 vs upstream 0.7)
                    # so dead floaters do not bloat rasterizer passes below budget, while leaving substantive
                    # retention decisions to age-gated cleanup and BitwiseMemoryController.
                    custom_floor = max(float(self.init_gaussian_th), float(getattr(self, "custom_densify_min_opacity", 0.04)))
                    prune_th = (
                        min(float(self.gaussian_th), custom_floor)
                        if (self.use_custom_mm and not self.disable_memory_management)
                        else self.gaussian_th
                    )
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        prune_th,
                        self.gaussian_extent,
                        self.size_threshold,
                    )
                    after = self.gaussians.get_xyz.shape[0]
                    self.record_telemetry("upstream_map_densify_prune",
                                          count_before=before,
                                          count_after=after)
                    self.save_pruning_summary()
                    gaussian_split = True
                    # Keep occ_aware_visibility aligned with new gaussian count
                    if after > before:
                        pad_len = after - before
                        for k in list(self.occ_aware_visibility.keys()):
                            vis = self.occ_aware_visibility[k]
                            if vis.shape[0] == before:
                                pad = torch.zeros(pad_len, dtype=vis.dtype, device=vis.device)
                                self.occ_aware_visibility[k] = torch.cat([vis, pad])
                    elif after < before:
                        for k in list(self.occ_aware_visibility.keys()):
                            self.occ_aware_visibility[k] = self.occ_aware_visibility[k][:after]

                ## Opacity reset (upstream maintenance; skipped under custom/mlp so controller governs eviction)
                if (self.iteration_count % self.gaussian_reset) == 0 and (
                    not update_gaussian
                ) and not self.disable_memory_management and not self.use_custom_mm:
                    Log("Resetting the opacity of non-visible Gaussians")
                    self.gaussians.reset_opacity_nonvisible(visibility_filter_acm)
                    gaussian_split = True

                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(self.iteration_count)
                self.keyframe_optimizers.step()
                self.keyframe_optimizers.zero_grad(set_to_none=True)
                # Pose update
                for cam_idx in range(min(frames_to_optimize, len(current_window))):
                    viewpoint = viewpoint_stack[cam_idx]
                    if viewpoint.uid == 0:
                        continue
                    update_pose(viewpoint)
            self.record_telemetry("map_iteration",
                                  mapping_enqueue_ms=(time.perf_counter() - iteration_start) * 1000)
        return gaussian_split

    def color_refinement(self):
        Log("Starting color refinement")

        iteration_total = 26000
        for iteration in tqdm(range(1, iteration_total + 1)):
            viewpoint_idx_stack = list(self.viewpoints.keys())
            viewpoint_cam_idx = viewpoint_idx_stack.pop(
                random.randint(0, len(viewpoint_idx_stack) - 1)
            )
            viewpoint_cam = self.viewpoints[viewpoint_cam_idx]
            render_pkg = render(
                viewpoint_cam, self.gaussians, self.pipeline_params, self.background
            )
            image, visibility_filter, radii = (
                render_pkg["render"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
            )

            gt_image = viewpoint_cam.original_image.cuda()
            Ll1 = l1_loss(image, gt_image)
            loss = (1.0 - self.opt_params.lambda_dssim) * (
                Ll1
            ) + self.opt_params.lambda_dssim * (1.0 - ssim(image, gt_image))
            loss.backward()
            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(iteration)
        Log("Map refinement done")

    def push_to_frontend(self, tag=None):
        if tag is None:
            tag = "sync_backend"
        if (
            self.optimize_memory_transport
            and tag == "sync_backend"
            and not self.frontend_queue.empty()
        ):
            # FrontEnd already has an unread backend snapshot queued; avoid piling up CUDA IPC handles.
            self.last_sent = 0
            return

        self.record_telemetry("sync_begin")
        self.last_sent = 0
        keyframes = []
        for kf_idx in self.current_window:
            kf = self.viewpoints[kf_idx]
            keyframes.append((kf_idx, kf.R.clone(), kf.T.clone()))

        # Bound backend callbacks must not enter a frontend snapshot: deepcopy
        # would recursively capture the process, queues and authentication key.
        densify_callback = self.gaussians.densify_admission_callback
        admission_callback = self.gaussians.candidate_admission_callback
        self.gaussians.densify_admission_callback = None
        self.gaussians.candidate_admission_callback = None

        # Under custom memory management, strip training-only Adam moments and gradient accumulators
        # from the FrontEnd rendering snapshot so CUDA IPC clones 1x params instead of 3x+ state.
        saved_opt = self.gaussians.optimizer
        saved_grad_accum = self.gaussians.xyz_gradient_accum
        saved_denom = self.gaussians.denom
        if self.optimize_memory_transport:
            if torch.cuda.is_available() and hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            self.gaussians.optimizer = None
            self.gaussians.xyz_gradient_accum = None
            self.gaussians.denom = None
        try:
            snapshot = clone_obj(self.gaussians)
        finally:
            self.gaussians.densify_admission_callback = densify_callback
            self.gaussians.candidate_admission_callback = admission_callback
            self.gaussians.optimizer = saved_opt
            self.gaussians.xyz_gradient_accum = saved_grad_accum
            self.gaussians.denom = saved_denom
        msg = [tag, snapshot, self.occ_aware_visibility, keyframes]
        self.frontend_queue.put(msg)
        self.record_telemetry("sync_enqueued")

    def run(self):
        # Enforce GPU VRAM limit inside the spawned backend child process
        gpu_lim = getattr(self, "gpu_limit_mem", None)
        if gpu_lim is None:
            gpu_lim = self.config.get("vram_limit_gb") or self.config.get("MemoryManagement", {}).get("vram_limit_gb")
        if gpu_lim is not None:
            try:
                from project_utils.memory_limit import limit_gpu_memory
                limit_gpu_memory(float(gpu_lim))
            except Exception as e:
                print(f"[BackEnd] Failed to apply GPU memory limit: {e}", flush=True)

        seed = self.config.get("Experiment", {}).get("seed")
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            o3d.utility.random.seed(seed)
        if self.config.get("Experiment", {}).get("cpu_transfer", False):
            # Only the transport changes: this is the same initially empty
            # GaussianModel that the parent normally passes through CUDA IPC.
            sh_degree = 3 if self.config["Training"]["spherical_harmonics"] else 0
            self.gaussians = GaussianModel(sh_degree, config=self.config)
            self.gaussians.init_lr(6.0)
            self.gaussians.training_setup(self.opt_params)
            self.background = torch.zeros(3, dtype=torch.float32, device="cuda")
        self.telemetry = RunTelemetry(self.config["Results"].get("save_dir"), "backend")
        if self.retention is not None and self.retention_config.get("event_diagnostics", False):
            self.retention_diagnostic_file = open(os.path.join(
                self.config["Results"]["save_dir"], "retention_events.jsonl"),
                "w", encoding="utf-8", buffering=1)
        self.record_telemetry("backend_start")
        try:
            while True:
                if self.backend_queue.empty():
                    if self.pause:
                        time.sleep(0.01)
                        continue
                    if len(self.current_window) == 0:
                        time.sleep(0.01)
                        continue

                    if self.single_thread:
                        time.sleep(0.01)
                        continue
                    self.map(self.current_window)
                    if self.last_sent >= 10:
                        self.map(self.current_window, prune=True, iters=10)
                        if self.use_custom_mm and not self.disable_memory_management:
                            self._enforce_bitwise_vram_budget(
                                self.frame_idx if self.frame_idx is not None else 0,
                                incoming_count=0,
                                reason="idle_map_threshold",
                                log_prefix="[BitwiseController Idle]",
                            )
                        self.push_to_frontend()
                    continue
                else:
                    data = self.backend_queue.get()
                if data[0] == "stop":
                    break
                elif data[0] == "pause":
                    self.pause = True
                elif data[0] == "unpause":
                    self.pause = False
                elif data[0] == "color_refinement":
                    self.color_refinement()
                    self.push_to_frontend()
                elif data[0] == "init":
                    cur_frame_idx = data[1]
                    self.frame_idx = cur_frame_idx
                    viewpoint = data[2]
                    depth_map = data[3]
                    Log("Resetting the system")
                    self.reset()

                    self.viewpoints[cur_frame_idx] = viewpoint
                    self.add_next_kf(
                        cur_frame_idx, viewpoint, depth_map=depth_map, init=True
                    )
                    self.initialize_map(cur_frame_idx, viewpoint)
                    self.push_to_frontend("init")

                elif data[0] == "keyframe":
                    cur_frame_idx = data[1]
                    self.frame_idx = cur_frame_idx
                    viewpoint = data[2]
                    current_window = data[3]
                    depth_map = data[4]
                    if self.retention is not None:
                        feedback_start = time.perf_counter()
                        block = data[5]
                        if self.retention_config.get("event_diagnostics", False):
                            prior_t = self.gaussians.metadata.tracking_ema.numpy().copy()
                            prior_seen = self.gaussians.metadata.last_seen_frame.numpy().copy()
                        self.gaussians.metadata.apply_feedback(
                            ids=block["ids"], version=block["version"],
                            sequence=block["sequence"], frames=block["frames"],
                            weighted_hits=block["weighted_hits"],
                            last_seen=block["last_seen"],
                            beta=2 ** (-1 / self.retention_config.get(
                                "visibility_half_life_frames", 20)))
                        feedback_elapsed = (time.perf_counter() - feedback_start) * 1000
                        self.policy_times_ms.append(feedback_elapsed)
                        self.record_telemetry("tracking_feedback",
                                              count_before=self.gaussians.get_xyz.shape[0],
                                              count_after=self.gaussians.get_xyz.shape[0],
                                              policy_wall_ms=feedback_elapsed)
                        if self.retention_diagnostic_file is not None:
                            meta = self.gaussians.metadata
                            self.retention_diagnostic_file.write(json.dumps({
                                "event": "feedback", "frame": cur_frame_idx,
                                "start_frame": block["start_frame"],
                                "end_frame": block["end_frame"],
                                "frames": block["frames"], "sequence": block["sequence"],
                                "map_version": block["version"],
                                "feedback_ids": len(block["ids"]),
                                "nonzero_weighted_hit_fraction": float(np.mean(
                                    np.asarray(block["weighted_hits"]) != 0)),
                                "last_seen_changed_count": int(np.count_nonzero(
                                    meta.last_seen_frame.numpy() != prior_seen)),
                                "T_before_quantiles": np.quantile(prior_t,
                                    [0, .1, .25, .5, .75, .9, 1]).tolist(),
                                "T_after_quantiles": np.quantile(meta.tracking_ema.numpy(),
                                    [0, .1, .25, .5, .75, .9, 1]).tolist(),
                                "feedback_apply_ms": feedback_elapsed,
                            }) + "\n")

                    self.viewpoints[cur_frame_idx] = viewpoint
                    self.current_window = current_window
                    self.add_next_kf(cur_frame_idx, viewpoint, depth_map=depth_map)

                    # When memory is constrained, offload viewpoints not in current_window to CPU
                    if self.bitwise_controller is not None or self.config.get("optimize_memory_transport", False):
                        curr_set = set(self.current_window)
                        for kf_id, vp in self.viewpoints.items():
                            if kf_id not in curr_set:
                                if hasattr(vp, "original_image") and isinstance(vp.original_image, torch.Tensor) and vp.original_image.is_cuda:
                                    vp.original_image = vp.original_image.cpu()

                    opt_params = []
                    frames_to_optimize = self.config["Training"]["pose_window"]
                    iter_per_kf = self.mapping_itr_num if self.single_thread else 10
                    if not self.initialized:
                        if (
                            len(self.current_window)
                            == self.config["Training"]["window_size"]
                        ):
                            frames_to_optimize = (
                                self.config["Training"]["window_size"] - 1
                            )
                            iter_per_kf = 50 if self.live_mode else 300
                            Log("Performing initial BA for initialization")
                        else:
                            iter_per_kf = self.mapping_itr_num
                    for cam_idx in range(len(self.current_window)):
                        if self.current_window[cam_idx] == 0:
                            continue
                        viewpoint = self.viewpoints[current_window[cam_idx]]
                        if cam_idx < frames_to_optimize:
                            opt_params.append(
                                {
                                    "params": [viewpoint.cam_rot_delta],
                                    "lr": self.config["Training"]["lr"]["cam_rot_delta"]
                                    * 0.5,
                                    "name": "rot_{}".format(viewpoint.uid),
                                }
                            )
                            opt_params.append(
                                {
                                    "params": [viewpoint.cam_trans_delta],
                                    "lr": self.config["Training"]["lr"][
                                        "cam_trans_delta"
                                    ]
                                    * 0.5,
                                    "name": "trans_{}".format(viewpoint.uid),
                                }
                            )
                        opt_params.append(
                            {
                                "params": [viewpoint.exposure_a],
                                "lr": 0.01,
                                "name": "exposure_a_{}".format(viewpoint.uid),
                            }
                        )
                        opt_params.append(
                            {
                                "params": [viewpoint.exposure_b],
                                "lr": 0.01,
                                "name": "exposure_b_{}".format(viewpoint.uid),
                            }
                        )
                    self.keyframe_optimizers = torch.optim.Adam(opt_params)

                    self.map(self.current_window, iters=iter_per_kf)
                    if (self.use_custom_mm and not self.disable_memory_management) or self.surrogate_snapshot_enabled:
                        self._sync_visibility_and_tracking_history(cur_frame_idx)
                    if not self.disable_memory_management:
                        self.map(self.current_window, prune=True)

                    if self.surrogate_snapshot_enabled:
                        self._snapshot_kf_counter += 1
                        ckpt_intv = max(1, int(self.surrogate_snapshot_cfg.get("checkpoint_every_kf", 2)))
                        if self._snapshot_kf_counter % ckpt_intv == 0:
                            self.log_surrogate_snapshot(cur_frame_idx, reason="checkpoint")
                    
                    if not self.disable_memory_management:
                        if self.bitwise_controller is not None and self.multi_heuristic_pruner is not None:
                            self._prune_stale_low_opacity(cur_frame_idx)
                            self._enforce_bitwise_vram_budget(
                                cur_frame_idx,
                                incoming_count=0,
                                reason="post_map_threshold",
                                log_prefix="[BitwiseController Post-Map]",
                            )
                        else:
                            limit_gb = self.retention_config.get("memory_limit_gb", None)
                            if limit_gb is not None and torch.cuda.is_available():
                                allocated = torch.cuda.memory_allocated()
                                total = limit_gb * (1024 ** 3)
                                utilization = allocated / total
                                
                                if utilization > 0.80:
                                    policy = self.retention_config.get("policy", "Opacity")
                                    print(f"Memory Utilization {utilization:.2f} > 0.80. Engaging {policy} pruning...", flush=True)
                                    
                                    if policy == "Opacity":
                                        from project_utils.map_pruning import prune_by_opacity
                                        threshold = 0.05
                                        while utilization > 0.70 and threshold <= 1.0:
                                            prune_mask = prune_by_opacity(self.gaussians, threshold)
                                            if prune_mask.any():
                                                keep = ~prune_mask
                                                self.occ_aware_visibility = {k: v[keep] for k, v in self.occ_aware_visibility.items()}
                                            utilization = torch.cuda.memory_allocated() / total
                                            threshold += 0.05
                                    elif policy == "Volume":
                                        from project_utils.map_pruning import prune_by_volume
                                        threshold = 0.1
                                        while utilization > 0.70 and threshold >= 0.01:
                                            prune_mask = prune_by_volume(self.gaussians, threshold)
                                            if prune_mask.any():
                                                keep = ~prune_mask
                                                self.occ_aware_visibility = {k: v[keep] for k, v in self.occ_aware_visibility.items()}
                                            utilization = torch.cuda.memory_allocated() / total
                                            threshold -= 0.01
                                    elif policy == "Visibility":
                                        from project_utils.map_pruning import prune_by_visibility
                                        threshold = 2
                                        while utilization > 0.70 and threshold <= 20:
                                            prune_mask = prune_by_visibility(self.gaussians, threshold)
                                            if prune_mask.any():
                                                keep = ~prune_mask
                                                self.occ_aware_visibility = {k: v[keep] for k, v in self.occ_aware_visibility.items()}
                                            utilization = torch.cuda.memory_allocated() / total
                                            threshold += 1
                                    elif policy == "VoxelGrid":
                                        from project_utils.map_pruning import prune_by_voxel_grid
                                        threshold = 0.01
                                        while utilization > 0.70 and threshold <= 1.0:
                                            prune_mask = prune_by_voxel_grid(self.gaussians, threshold)
                                            if prune_mask.any():
                                                keep = ~prune_mask
                                                self.occ_aware_visibility = {k: v[keep] for k, v in self.occ_aware_visibility.items()}
                                            utilization = torch.cuda.memory_allocated() / total
                                            threshold *= 1.5
                                    elif policy == "Density":
                                        from project_utils.map_pruning import prune_by_density
                                        threshold = 1.0
                                        while utilization > 0.70 and threshold <= 1000.0:
                                            prune_mask = prune_by_density(self.gaussians, threshold)
                                            if prune_mask.any():
                                                keep = ~prune_mask
                                                self.occ_aware_visibility = {k: v[keep] for k, v in self.occ_aware_visibility.items()}
                                            utilization = torch.cuda.memory_allocated() / total
                                            threshold *= 2.0
                                            
                                    print(f"Pruning finished. New utilization: {utilization:.2f}", flush=True)

                    self.push_to_frontend("keyframe")
                    if self.retention is not None:
                        self.gaussians.metadata.kf_event_index += 1
                else:
                    raise Exception("Unprocessed data", data)
        except BaseException as e:
            is_oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
            if is_oom:
                print(f"\n[BackEnd] >>> CUDA OUT OF MEMORY ERROR in BackEnd process: {e} <<<", flush=True)
                save_dir = self.config.get("Results", {}).get("save_dir")
                if save_dir:
                    try:
                        with open(os.path.join(save_dir, "OOM_CRASH.flag"), "w", encoding="utf-8") as f:
                            f.write(str(e))
                    except Exception:
                        pass
                self.save_pruning_summary()
            raise

        self.save_pruning_summary()
        while not self.backend_queue.empty():
            try:
                self.backend_queue.get_nowait()
            except Exception:
                break
        while not self.frontend_queue.empty():
            try:
                self.frontend_queue.get_nowait()
            except Exception:
                break
        self.record_telemetry("backend_stop")
        if self.retention is not None and self.config["Results"].get("save_dir"):
            timings = np.asarray(self.policy_times_ms)
            with open(os.path.join(self.config["Results"]["save_dir"],
                                   "retention_summary.json"), "w", encoding="utf-8") as file:
                json.dump({
                    "policy": self.retention_config["policy"],
                    "row_ceiling": self.retention.maximum,
                    "max_live_rows": max(self.retention.max_observed,
                                         self.gaussians.max_live_rows),
                    "final_rows": int(self.gaussians.get_xyz.shape[0]),
                    "row_violations": self.retention.violations,
                    "attempted_growth": self.retention.attempted_growth,
                    "admitted_growth": self.retention.admitted_growth,
                    "rejected_growth": self.retention.rejected_growth,
                    "policy_wall_ms_median": (float(np.median(timings)) if len(timings) else 0),
                    "policy_wall_ms_p95": (float(np.percentile(timings, 95)) if len(timings) else 0),
                    "policy_wall_ms_total": float(timings.sum()),
                    "backend_cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "backend_cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                }, file, indent=2)
        self.telemetry.close()
        if self.retention_diagnostic_file is not None:
            self.retention_diagnostic_file.close()
        return
