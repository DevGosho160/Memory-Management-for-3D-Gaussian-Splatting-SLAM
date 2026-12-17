import os
import time

import numpy as np
import torch
import torch.multiprocessing as mp

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2, getWorld2View2
from gui import gui_utils
from utils.camera_utils import Camera
from utils.eval_utils import eval_ate, save_gaussians
from utils.logging_utils import Log
from utils.multiprocessing_utils import clone_obj
from utils.pose_utils import update_pose
from utils.run_telemetry import RunTelemetry
from utils.slam_utils import get_loss_tracking, get_median_depth


class FrontEnd(mp.Process):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.optimize_memory_transport = (config.get("optimize_memory_transport", False)
                                          or config.get("use_custom_memory_controller", False))
        self.background = None
        self.pipeline_params = None
        self.frontend_queue = None
        self.backend_queue = None
        self.q_main2vis = None
        self.q_vis2main = None

        self.initialized = False
        self.kf_indices = []
        self.monocular = config["Training"]["monocular"]
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.current_window = []

        self.reset = True
        self.requested_init = False
        self.requested_keyframe = 0
        self.use_every_n_frames = 1
        self._cleaned_kf_indices = set()

        self.gaussians = None
        self.cameras = dict()
        self.device = "cuda:0"
        self.pause = False
        self.backend_worker = None
        self.feedback_sequence = 0
        self.feedback_hits = None
        self.feedback_last_seen = None
        self.feedback_frames = 0
        self.feedback_start = None

    def set_hyperparams(self):
        self.save_dir = self.config["Results"]["save_dir"]
        self.save_results = self.config["Results"]["save_results"]
        self.save_trj = self.config["Results"]["save_trj"]
        self.save_trj_kf_intv = self.config["Results"]["save_trj_kf_intv"]

        self.tracking_itr_num = self.config["Training"]["tracking_itr_num"]
        self.kf_interval = self.config["Training"]["kf_interval"]
        self.window_size = self.config["Training"]["window_size"]
        self.single_thread = self.config["Training"]["single_thread"]
        self.retention_enabled = self.config.get("Retention", {}).get("enabled", False)
        self.feedback_beta = 2 ** (-1 / self.config.get("Retention", {}).get(
            "visibility_half_life_frames", 20))

    def _reset_feedback_block(self):
        if not self.retention_enabled or self.gaussians is None:
            return
        n = self.gaussians.get_xyz.shape[0]
        self.feedback_hits = torch.zeros(n, device="cuda", dtype=torch.float32)
        self.feedback_last_seen = torch.full((n,), -1, device="cuda", dtype=torch.int32)
        self.feedback_frames = 0
        self.feedback_start = None

    def _accumulate_feedback(self, frame_idx, viewpoint):
        if not self.retention_enabled:
            return
        if self.feedback_hits is None:
            self._reset_feedback_block()
        with torch.no_grad():
            final_render = render(viewpoint, self.gaussians,
                                  self.pipeline_params, self.background)
            hits = final_render["n_touched"] > 0
            if hits.numel() != self.feedback_hits.numel():
                raise ValueError("Frontend tracking feedback lost row alignment")
            self.feedback_hits.mul_(self.feedback_beta).add_(
                hits.float(), alpha=1 - self.feedback_beta)
            self.feedback_last_seen[hits] = frame_idx
        if self.feedback_start is None:
            self.feedback_start = frame_idx
        self.feedback_frames += 1

    def _take_feedback_block(self, frame_idx):
        if not self.retention_enabled:
            return None
        meta = self.gaussians.metadata
        block = {
            "ids": meta.gaussian_id.clone(),
            "version": meta.map_version,
            "sequence": self.feedback_sequence,
            "frames": self.feedback_frames,
            "start_frame": self.feedback_start,
            "end_frame": frame_idx,
            "weighted_hits": self.feedback_hits.cpu(),
            "last_seen": self.feedback_last_seen.cpu(),
        }
        self.feedback_sequence += 1
        self._reset_feedback_block()
        return block

    def add_new_keyframe(self, cur_frame_idx, depth=None, opacity=None, init=False):
        rgb_boundary_threshold = self.config["Training"]["rgb_boundary_threshold"]
        self.kf_indices.append(cur_frame_idx)
        viewpoint = self.cameras[cur_frame_idx]
        gt_img = viewpoint.original_image.cuda()
        valid_rgb = (gt_img.sum(dim=0) > rgb_boundary_threshold)[None]
        if self.monocular:
            if depth is None:
                initial_depth = 2 * torch.ones(1, gt_img.shape[1], gt_img.shape[2])
                initial_depth += torch.randn_like(initial_depth) * 0.3
            else:
                depth = depth.detach().clone()
                opacity = opacity.detach()
                use_inv_depth = False
                if use_inv_depth:
                    inv_depth = 1.0 / depth
                    inv_median_depth, inv_std, valid_mask = get_median_depth(
                        inv_depth, opacity, mask=valid_rgb, return_std=True
                    )
                    invalid_depth_mask = torch.logical_or(
                        inv_depth > inv_median_depth + inv_std,
                        inv_depth < inv_median_depth - inv_std,
                    )
                    invalid_depth_mask = torch.logical_or(
                        invalid_depth_mask, ~valid_mask
                    )
                    inv_depth[invalid_depth_mask] = inv_median_depth
                    inv_initial_depth = inv_depth + torch.randn_like(
                        inv_depth
                    ) * torch.where(invalid_depth_mask, inv_std * 0.5, inv_std * 0.2)
                    initial_depth = 1.0 / inv_initial_depth
                else:
                    median_depth, std, valid_mask = get_median_depth(
                        depth, opacity, mask=valid_rgb, return_std=True
                    )
                    invalid_depth_mask = torch.logical_or(
                        depth > median_depth + std, depth < median_depth - std
                    )
                    invalid_depth_mask = torch.logical_or(
                        invalid_depth_mask, ~valid_mask
                    )
                    depth[invalid_depth_mask] = median_depth
                    initial_depth = depth + torch.randn_like(depth) * torch.where(
                        invalid_depth_mask, std * 0.5, std * 0.2
                    )

                initial_depth[~valid_rgb] = 0  # Ignore the invalid rgb pixels
            return initial_depth.cpu().numpy()[0]
        # use the observed depth
        initial_depth = torch.from_numpy(viewpoint.depth).unsqueeze(0)
        initial_depth[~valid_rgb.cpu()] = 0  # Ignore the invalid rgb pixels
        return initial_depth[0].numpy()

    def initialize(self, cur_frame_idx, viewpoint):
        self.initialized = not self.monocular
        self.kf_indices = []
        self._cleaned_kf_indices.clear()
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.current_window = []
        self.feedback_sequence = 0
        self.feedback_hits = None
        # remove everything from the queues
        while not self.backend_queue.empty():
            self.backend_queue.get()

        # Initialise the frame at the ground truth pose
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)

        self.kf_indices = []
        depth_map = self.add_new_keyframe(cur_frame_idx, init=True)
        self.request_init(cur_frame_idx, viewpoint, depth_map)
        self.reset = False

    def tracking(self, cur_frame_idx, viewpoint):
        prev = self.cameras[cur_frame_idx - self.use_every_n_frames]
        viewpoint.update_RT(prev.R, prev.T)

        opt_params = []
        opt_params.append(
            {
                "params": [viewpoint.cam_rot_delta],
                "lr": self.config["Training"]["lr"]["cam_rot_delta"],
                "name": "rot_{}".format(viewpoint.uid),
            }
        )
        opt_params.append(
            {
                "params": [viewpoint.cam_trans_delta],
                "lr": self.config["Training"]["lr"]["cam_trans_delta"],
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

        pose_optimizer = torch.optim.Adam(opt_params)
        for tracking_itr in range(self.tracking_itr_num):
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            image, depth, opacity = (
                render_pkg["render"],
                render_pkg["depth"],
                render_pkg["opacity"],
            )
            pose_optimizer.zero_grad()
            loss_tracking = get_loss_tracking(
                self.config, image, depth, opacity, viewpoint
            )
            loss_tracking.backward()

            with torch.no_grad():
                pose_optimizer.step()
                converged = update_pose(viewpoint)

            if tracking_itr % 10 == 0:
                self.q_main2vis.put(
                    gui_utils.GaussianPacket(
                        current_frame=viewpoint,
                        gtcolor=viewpoint.original_image,
                        gtdepth=viewpoint.depth
                        if not self.monocular
                        else np.zeros((viewpoint.image_height, viewpoint.image_width)),
                    )
                )
            if converged:
                break

        self.median_depth = get_median_depth(depth, opacity)
        return render_pkg

    @staticmethod
    def _align_vis_mask(mask: torch.Tensor, target_len: int) -> torch.Tensor:
        if mask.shape[0] == target_len:
            return mask
        elif mask.shape[0] < target_len:
            pad = torch.zeros(target_len - mask.shape[0], dtype=mask.dtype, device=mask.device)
            return torch.cat([mask, pad])
        else:
            return mask[:target_len]

    def is_keyframe(
        self,
        cur_frame_idx,
        last_keyframe_idx,
        cur_frame_visibility_filter,
        occ_aware_visibility,
    ):
        kf_translation = self.config["Training"]["kf_translation"]
        kf_min_translation = self.config["Training"]["kf_min_translation"]
        kf_overlap = self.config["Training"]["kf_overlap"]

        curr_frame = self.cameras[cur_frame_idx]
        last_kf = self.cameras[last_keyframe_idx]
        pose_CW = getWorld2View2(curr_frame.R, curr_frame.T)
        last_kf_CW = getWorld2View2(last_kf.R, last_kf.T)
        last_kf_WC = torch.linalg.inv(last_kf_CW)
        dist = torch.norm((pose_CW @ last_kf_WC)[0:3, 3])
        dist_check = dist > kf_translation * self.median_depth
        dist_check2 = dist > kf_min_translation * self.median_depth

        if last_keyframe_idx not in occ_aware_visibility:
            return dist_check

        last_vis = self._align_vis_mask(
            occ_aware_visibility[last_keyframe_idx], cur_frame_visibility_filter.shape[0]
        )
        union = torch.logical_or(
            cur_frame_visibility_filter, last_vis
        ).count_nonzero()
        intersection = torch.logical_and(
            cur_frame_visibility_filter, last_vis
        ).count_nonzero()
        point_ratio_2 = intersection / union
        return (point_ratio_2 < kf_overlap and dist_check2) or dist_check

    def add_to_window(
        self, cur_frame_idx, cur_frame_visibility_filter, occ_aware_visibility, window
    ):
        N_dont_touch = 2
        window = [cur_frame_idx] + window
        # remove frames which has little overlap with the current frame
        curr_frame = self.cameras[cur_frame_idx]
        to_remove = []
        removed_frame = None
        for i in range(N_dont_touch, len(window)):
            kf_idx = window[i]
            if kf_idx not in occ_aware_visibility:
                continue
            kf_vis = self._align_vis_mask(
                occ_aware_visibility[kf_idx], cur_frame_visibility_filter.shape[0]
            )
            # szymkiewicz–simpson coefficient
            intersection = torch.logical_and(
                cur_frame_visibility_filter, kf_vis
            ).count_nonzero()
            denom = min(
                cur_frame_visibility_filter.count_nonzero(),
                kf_vis.count_nonzero(),
            )
            point_ratio_2 = intersection / denom
            cut_off = (
                self.config["Training"]["kf_cutoff"]
                if "kf_cutoff" in self.config["Training"]
                else 0.4
            )
            if not self.initialized:
                cut_off = 0.4
            if point_ratio_2 <= cut_off:
                to_remove.append(kf_idx)

        if to_remove:
            window.remove(to_remove[-1])
            removed_frame = to_remove[-1]
        kf_0_WC = torch.linalg.inv(getWorld2View2(curr_frame.R, curr_frame.T))

        if len(window) > self.config["Training"]["window_size"]:
            # we need to find the keyframe to remove...
            inv_dist = []
            for i in range(N_dont_touch, len(window)):
                inv_dists = []
                kf_i_idx = window[i]
                kf_i = self.cameras[kf_i_idx]
                kf_i_CW = getWorld2View2(kf_i.R, kf_i.T)
                for j in range(N_dont_touch, len(window)):
                    if i == j:
                        continue
                    kf_j_idx = window[j]
                    kf_j = self.cameras[kf_j_idx]
                    kf_j_WC = torch.linalg.inv(getWorld2View2(kf_j.R, kf_j.T))
                    T_CiCj = kf_i_CW @ kf_j_WC
                    inv_dists.append(1.0 / (torch.norm(T_CiCj[0:3, 3]) + 1e-6).item())
                T_CiC0 = kf_i_CW @ kf_0_WC
                k = torch.sqrt(torch.norm(T_CiC0[0:3, 3])).item()
                inv_dist.append(k * sum(inv_dists))

            idx = np.argmax(inv_dist)
            removed_frame = window[N_dont_touch + idx]
            window.remove(removed_frame)

        return window, removed_frame

    def request_keyframe(self, cur_frame_idx, viewpoint, current_window, depthmap):
        msg = ["keyframe", cur_frame_idx, viewpoint, current_window, depthmap]
        if self.retention_enabled:
            msg.append(self._take_feedback_block(cur_frame_idx))
        self.backend_queue.put(msg)
        self.requested_keyframe += 1

    def reqeust_mapping(self, cur_frame_idx, viewpoint):
        msg = ["map", cur_frame_idx, viewpoint]
        self.backend_queue.put(msg)

    def request_init(self, cur_frame_idx, viewpoint, depth_map):
        msg = ["init", cur_frame_idx, viewpoint, depth_map]
        self.backend_queue.put(msg)
        self.requested_init = True

    def sync_backend(self, data):
        self.gaussians = data[1]
        self._reset_feedback_block()
        occ_aware_visibility = data[2]
        keyframes = data[3]
        self.occ_aware_visibility = occ_aware_visibility

        for kf_id, kf_R, kf_T in keyframes:
            self.cameras[kf_id].update_RT(kf_R.clone(), kf_T.clone())

    def _cleanup_acknowledged_keyframes(self):
        """Frees dead RGB/grad_mask CUDA tensors on keyframes already received by BackEnd."""
        if not self.optimize_memory_transport:
            return
        cleaned_any = False
        for kf_id in self.kf_indices:
            if kf_id in self._cleaned_kf_indices:
                continue
            cam = self.cameras.get(kf_id)
            if cam is not None:
                cam.clean()
                self._cleaned_kf_indices.add(kf_id)
                cleaned_any = True
        if cleaned_any and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def cleanup(self, cur_frame_idx):
        self.cameras[cur_frame_idx].clean()
        if cur_frame_idx % 10 == 0:
            torch.cuda.empty_cache()

    def run(self):
        gpu_lim = getattr(self, "gpu_limit_mem", None)
        if gpu_lim is None:
            gpu_lim = self.config.get("vram_limit_gb") or self.config.get("MemoryManagement", {}).get("vram_limit_gb")
        if gpu_lim is not None:
            try:
                from project_utils.memory_limit import limit_gpu_memory
                limit_gpu_memory(float(gpu_lim))
            except Exception:
                pass

        telemetry = RunTelemetry(self.save_dir, "frontend")
        cur_frame_idx = 0
        projection_matrix = getProjectionMatrix2(
            znear=0.01,
            zfar=100.0,
            fx=self.dataset.fx,
            fy=self.dataset.fy,
            cx=self.dataset.cx,
            cy=self.dataset.cy,
            W=self.dataset.width,
            H=self.dataset.height,
        ).transpose(0, 1)
        projection_matrix = projection_matrix.to(device=self.device)
        tic = torch.cuda.Event(enable_timing=True)
        toc = torch.cuda.Event(enable_timing=True)

        while True:
            if self.backend_worker is not None and not self.backend_worker.is_alive():
                time.sleep(0.1)
                oom_flag = os.path.join(self.save_dir, "OOM_CRASH.flag")
                if os.path.exists(oom_flag):
                    with open(oom_flag, "r", encoding="utf-8") as f:
                        oom_msg = f.read().strip()
                    raise torch.cuda.OutOfMemoryError(f"Backend process terminated with CUDA OutOfMemoryError: {oom_msg}")
                raise RuntimeError(
                    f"Backend exited before the frontend completed "
                    f"(exit code {getattr(self.backend_worker, 'exitcode', None)})"
                )
            if self.q_vis2main.empty():
                if self.pause:
                    continue
            else:
                data_vis2main = self.q_vis2main.get()
                self.pause = data_vis2main.flag_pause
                if self.pause:
                    self.backend_queue.put(["pause"])
                    continue
                else:
                    self.backend_queue.put(["unpause"])

            if self.frontend_queue.empty():
                tic.record()
                if cur_frame_idx >= len(self.dataset):
                    # Finish any final keyframe before saving/evaluating the map.
                    # Otherwise a late backend update can arrive after the
                    # frontend has already captured its final snapshot.
                    if self.requested_init or self.requested_keyframe > 0:
                        time.sleep(0.01)
                        continue
                    if self.gaussians is not None:
                        telemetry.record("frontend_complete", self.gaussians,
                                         frame_idx=cur_frame_idx,
                                         iteration=self.iteration_count,
                                         retained_keyframes=len(self.kf_indices),
                                         window_keyframes=len(self.current_window))
                    if self.save_results:
                        if self.config.get("Evaluation", {}).get("pose_ids") == "all":
                            eval_ate(
                                self.cameras, self.kf_indices, self.save_dir, 0,
                                final=True, monocular=self.monocular,
                                pose_ids=list(range(len(self.dataset))),
                                label_override="fixed_final",
                            )
                        eval_ate(
                            self.cameras,
                            self.kf_indices,
                            self.save_dir,
                            0,
                            final=True,
                            monocular=self.monocular,
                        )
                        save_gaussians(
                            self.gaussians, self.save_dir, "final", final=True
                        )
                    break

                if self.requested_init:
                    time.sleep(0.01)
                    continue

                if self.single_thread and self.requested_keyframe > 0:
                    time.sleep(0.01)
                    continue

                if not self.initialized and self.requested_keyframe > 0:
                    time.sleep(0.01)
                    continue

                viewpoint = Camera.init_from_dataset(
                    self.dataset, cur_frame_idx, projection_matrix
                )
                viewpoint.compute_grad_mask(self.config)

                self.cameras[cur_frame_idx] = viewpoint

                if self.reset:
                    self.initialize(cur_frame_idx, viewpoint)
                    self.current_window.append(cur_frame_idx)
                    if self.gaussians is not None:
                        telemetry.record("frontend_initialize_requested", self.gaussians,
                                         frame_idx=cur_frame_idx,
                                         retained_keyframes=len(self.kf_indices),
                                         window_keyframes=len(self.current_window))
                    cur_frame_idx += 1
                    continue

                self.initialized = self.initialized or (
                    len(self.current_window) == self.window_size
                )

                # Tracking
                render_pkg = self.tracking(cur_frame_idx, viewpoint)
                feedback_start = time.perf_counter()
                self._accumulate_feedback(cur_frame_idx, viewpoint)
                if self.retention_enabled:
                    torch.cuda.synchronize()
                    telemetry.record("tracking_feedback_accumulate", self.gaussians,
                                     frame_idx=cur_frame_idx,
                                     policy_wall_ms=(time.perf_counter() - feedback_start) * 1000)

                current_window_dict = {}
                current_window_dict[self.current_window[0]] = self.current_window[1:]
                keyframes = [self.cameras[kf_idx] for kf_idx in self.current_window]

                self.q_main2vis.put(
                    gui_utils.GaussianPacket(
                        gaussians=clone_obj(self.gaussians),
                        current_frame=viewpoint,
                        keyframes=keyframes,
                        kf_window=current_window_dict,
                    )
                )

                if self.requested_keyframe > 0:
                    self.cleanup(cur_frame_idx)
                    cur_frame_idx += 1
                    continue

                last_keyframe_idx = self.current_window[0]
                check_time = (cur_frame_idx - last_keyframe_idx) >= self.kf_interval
                curr_visibility = (render_pkg["n_touched"] > 0).long()
                create_kf = self.is_keyframe(
                    cur_frame_idx,
                    last_keyframe_idx,
                    curr_visibility,
                    self.occ_aware_visibility,
                )
                if len(self.current_window) < self.window_size:
                    if last_keyframe_idx in self.occ_aware_visibility:
                        last_vis = self._align_vis_mask(
                            self.occ_aware_visibility[last_keyframe_idx], curr_visibility.shape[0]
                        )
                        union = torch.logical_or(
                            curr_visibility, last_vis
                        ).count_nonzero()
                        intersection = torch.logical_and(
                            curr_visibility, last_vis
                        ).count_nonzero()
                        point_ratio = intersection / union
                        create_kf = (
                            check_time
                            and point_ratio < self.config["Training"]["kf_overlap"]
                        )
                    else:
                        create_kf = check_time
                if self.single_thread:
                    create_kf = check_time and create_kf
                if create_kf:
                    self.current_window, removed = self.add_to_window(
                        cur_frame_idx,
                        curr_visibility,
                        self.occ_aware_visibility,
                        self.current_window,
                    )
                    if self.monocular and not self.initialized and removed is not None:
                        self.reset = True
                        Log(
                            "Keyframes lacks sufficient overlap to initialize the map, resetting."
                        )
                        continue
                    depth_map = self.add_new_keyframe(
                        cur_frame_idx,
                        depth=render_pkg["depth"],
                        opacity=render_pkg["opacity"],
                        init=False,
                    )
                    self.request_keyframe(
                        cur_frame_idx, viewpoint, self.current_window, depth_map
                    )
                else:
                    self.cleanup(cur_frame_idx)
                telemetry.record("frontend_frame", self.gaussians,
                                 frame_idx=cur_frame_idx,
                                 iteration=self.iteration_count,
                                 retained_keyframes=len(self.kf_indices),
                                 window_keyframes=len(self.current_window))
                cur_frame_idx += 1

                if (
                    self.save_results
                    and self.save_trj
                    and create_kf
                    and len(self.kf_indices) % self.save_trj_kf_intv == 0
                ):
                    Log("Evaluating ATE at frame: ", cur_frame_idx)
                    eval_ate(
                        self.cameras,
                        self.kf_indices,
                        self.save_dir,
                        cur_frame_idx,
                        monocular=self.monocular,
                    )
                toc.record()
                torch.cuda.synchronize()
                if create_kf:
                    # throttle at 3fps when keyframe is added
                    duration = tic.elapsed_time(toc)
                    time.sleep(max(0.01, 1.0 / 3.0 - duration / 1000))
            else:
                data = self.frontend_queue.get()
                if data[0] == "sync_backend":
                    self.sync_backend(data)

                elif data[0] == "keyframe":
                    self.sync_backend(data)
                    self.requested_keyframe -= 1
                    self._cleanup_acknowledged_keyframes()

                elif data[0] == "init":
                    self.sync_backend(data)
                    self.requested_init = False
                    self._cleanup_acknowledged_keyframes()

                elif data[0] == "stop":
                    Log("Frontend Stopped.")
                    break
                if self.optimize_memory_transport:
                    del data
                    if cur_frame_idx % 5 == 0 and hasattr(torch.cuda, "ipc_collect"):
                        torch.cuda.ipc_collect()
        telemetry.close()
