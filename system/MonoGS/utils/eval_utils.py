import json
import os

import cv2
import evo
import numpy as np
import torch
from evo.core import metrics, trajectory
from evo.core.metrics import PoseRelation, Unit
from evo.core.trajectory import PosePath3D, PoseTrajectory3D
from evo.tools import plot
from evo.tools.plot import PlotMode
from evo.tools.settings import SETTINGS
from matplotlib import pyplot as plt
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

import wandb
from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.image_utils import psnr
from gaussian_splatting.utils.loss_utils import ssim
from gaussian_splatting.utils.system_utils import mkdir_p
from utils.logging_utils import Log


def evaluate_evo(poses_gt, poses_est, plot_dir, label, monocular=False):
    ## Plot
    traj_ref = PosePath3D(poses_se3=poses_gt)
    traj_est = PosePath3D(poses_se3=poses_est)
    # Current evo aligns PosePath3D in place; the former module helper was removed.
    import evo.core.trajectory as evo_trj
    try:
        traj_est_aligned = evo_trj.align_trajectory(traj_est, traj_ref, correct_scale=monocular)
    except Exception as e:
        Log(f"Trajectory alignment skipped: {e}", tag="Eval")
        return None

    ## RMSE
    pose_relation = metrics.PoseRelation.translation_part
    data = (traj_ref, traj_est_aligned)
    ape_metric = metrics.APE(pose_relation)
    ape_metric.process_data(data)
    ape_stat = ape_metric.get_statistic(metrics.StatisticsType.rmse)
    ape_stats = ape_metric.get_all_statistics()
    Log(r"RMSE ATE \[m]", ape_stat, tag="Eval")

    with open(
        os.path.join(plot_dir, "stats_{}.json".format(str(label))),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(ape_stats, f, indent=4)

    return ape_stat


def eval_ate(frames, kf_ids, save_dir, iterations, final=False, monocular=False,
             pose_ids=None, label_override=None):
    trj_data = dict()
    selected_ids = kf_ids if pose_ids is None else pose_ids
    latest_frame_idx = selected_ids[-1] + 2 if final else selected_ids[-1] + 1
    trj_id, trj_est, trj_gt = [], [], []
    trj_est_np, trj_gt_np = [], []

    def gen_pose_matrix(R, T):
        pose = np.eye(4)
        pose[0:3, 0:3] = R.cpu().numpy()
        pose[0:3, 3] = T.cpu().numpy()
        return pose

    for kf_id in selected_ids:
        kf = frames[kf_id]
        pose_est = np.linalg.inv(gen_pose_matrix(kf.R, kf.T))
        pose_gt = np.linalg.inv(gen_pose_matrix(kf.R_gt, kf.T_gt))

        trj_id.append(frames[kf_id].uid)
        trj_est.append(pose_est.tolist())
        trj_gt.append(pose_gt.tolist())

        trj_est_np.append(pose_est)
        trj_gt_np.append(pose_gt)

    trj_data["trj_id"] = trj_id
    trj_data["trj_est"] = trj_est
    trj_data["trj_gt"] = trj_gt

    plot_dir = os.path.join(save_dir, "plot")
    mkdir_p(plot_dir)

    label_evo = label_override or ("final" if final else "{:04}".format(iterations))
    with open(
        os.path.join(plot_dir, f"trj_{label_evo}.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(trj_data, f, indent=4)

    ate = evaluate_evo(
        poses_gt=trj_gt_np,
        poses_est=trj_est_np,
        plot_dir=plot_dir,
        label=label_evo,
        monocular=monocular,
    )
    # wandb.log({"frame_idx": latest_frame_idx, "ate": ate})
    return ate


def eval_rendering(
    frames,
    gaussians,
    dataset,
    save_dir,
    pipe,
    background,
    kf_indices,
    iteration="final",
    rendering_ids=None,
):
    interval = 5
    img_pred, img_gt, saved_frame_idx = [], [], []
    end_idx = len(frames) - 1 if iteration == "final" or "before_opt" else iteration
    psnr_array, ssim_array, lpips_array = [], [], []
    lpips_device = torch.device("cuda")
    try:
        cal_lpips = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ).to(lpips_device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        lpips_device = torch.device("cpu")
        cal_lpips = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ).to(lpips_device)
    candidate_ids = range(0, end_idx, interval) if rendering_ids is None else rendering_ids
    with torch.no_grad():
        for idx in candidate_ids:
            if rendering_ids is None and idx in kf_indices:
                continue
            if idx not in frames:
                raise ValueError(f"Fixed rendering frame {idx} is missing")
            saved_frame_idx.append(idx)
            frame = frames[idx]
            gt_image, _, _ = dataset[idx]

            rendering = render(frame, gaussians, pipe, background)["render"]
            image = torch.clamp(rendering, 0.0, 1.0)

            gt = (gt_image.cpu().numpy().transpose((1, 2, 0)) * 255).astype(np.uint8)
            pred = (image.detach().cpu().numpy().transpose((1, 2, 0)) * 255).astype(
                np.uint8
            )
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
            pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)
            img_pred.append(pred)
            img_gt.append(gt)

            mask = gt_image > 0

            psnr_score = psnr((image[mask]).unsqueeze(0), (gt_image[mask]).unsqueeze(0))
            ssim_score = ssim((image).unsqueeze(0), (gt_image).unsqueeze(0))
            if lpips_device.type == "cuda":
                try:
                    lpips_score = cal_lpips((image).unsqueeze(0), (gt_image).unsqueeze(0))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    lpips_device = torch.device("cpu")
                    cal_lpips = cal_lpips.to(lpips_device)
                    lpips_score = cal_lpips(
                        image.detach().cpu().unsqueeze(0),
                        gt_image.detach().cpu().unsqueeze(0),
                    )
            else:
                lpips_score = cal_lpips(
                    image.detach().cpu().unsqueeze(0),
                    gt_image.detach().cpu().unsqueeze(0),
                )

            psnr_array.append(psnr_score.item())
            ssim_array.append(ssim_score.item())
            lpips_array.append(lpips_score.item())
    del cal_lpips
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    output = dict()
    output["mean_psnr"] = float(np.mean(psnr_array))
    output["mean_ssim"] = float(np.mean(ssim_array))
    output["mean_lpips"] = float(np.mean(lpips_array))
    output["view_ids"] = saved_frame_idx

    Log(
        f'mean psnr: {output["mean_psnr"]}, ssim: {output["mean_ssim"]}, lpips: {output["mean_lpips"]}',
        tag="Eval",
    )

    psnr_save_dir = os.path.join(save_dir, "psnr", str(iteration))
    mkdir_p(psnr_save_dir)

    json.dump(
        output,
        open(os.path.join(psnr_save_dir, "final_result.json"), "w", encoding="utf-8"),
        indent=4,
    )
    return output


def save_gaussians(gaussians, name, iteration, final=False):
    if name is None:
        return
    if final:
        point_cloud_path = os.path.join(name, "point_cloud/final")
    else:
        point_cloud_path = os.path.join(
            name, "point_cloud/iteration_{}".format(str(iteration))
        )
    gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
