"""Unit and integration tests for Offline Surrogate Training & Contribution Analysis."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from system.common.surrogate_trainer import (
    HEURISTIC_NAMES,
    compute_taylor_opacity_sensitivity,
    load_surrogate_snapshots,
    save_surrogate_analysis_artifacts,
    save_surrogate_snapshot,
    train_and_analyze_surrogates,
)


class TestSurrogateTrainer(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="surrogate_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_regression_recovers_dominant_heuristics(self):
        rng = np.random.default_rng(123)
        snap_dir = os.path.join(self.tmp_dir, "snapshots")
        os.makedirs(snap_dir, exist_ok=True)

        # Create 4 snapshots across 2 synthetic segments with known ground-truth signal:
        # opacity (strongest), visibility (2nd), tracking_history (3rd), det_random (noise)
        for idx, seg in enumerate(["seg_a", "seg_a", "seg_b", "seg_b"]):
            n = 1500
            scores_np = rng.uniform(0.0, 1.0, size=(n, len(HEURISTIC_NAMES))).astype(np.float32)
            y_true = (
                5.0 * scores_np[:, 0]   # opacity
                + 2.5 * scores_np[:, 1] # visibility
                + 1.2 * scores_np[:, 4] # tracking_history
                + 0.2 * scores_np[:, 6] # gaussian_size
                + rng.normal(0.0, 0.05, size=n)
            )
            y_true = np.maximum(0.0, y_true).astype(np.float32)
            scores_dict = {h: torch.from_numpy(scores_np[:, j]) for j, h in enumerate(HEURISTIC_NAMES)}
            save_surrogate_snapshot(
                os.path.join(snap_dir, f"snapshot_{seg}_kf{idx:05d}.pt"),
                scores_dict=scores_dict,
                taylor_importance=torch.from_numpy(y_true),
                metadata={"dataset": "synth", "segment_name": seg, "frame_idx": idx * 10},
            )

        ds = load_surrogate_snapshots(snap_dir, target_transform="raw", seed=42)
        analysis = train_and_analyze_surrogates(ds, val_fraction=0.25, seed=42, n_perm_repeats=4)

        ranking = [r["heuristic"] for r in analysis["contribution_ranking"]]
        self.assertEqual(ranking[0], "opacity")
        self.assertEqual(ranking[1], "visibility")
        self.assertEqual(ranking[2], "tracking_history")

        # Noise feature (det_random) must receive near-zero learned weight & lowest contribution
        nnls_w = analysis["learned_weights"]["nnls"]
        self.assertLess(nnls_w["det_random"], 0.03)
        self.assertGreater(nnls_w["opacity"], nnls_w["visibility"])
        self.assertGreater(nnls_w["visibility"], nnls_w["tracking_history"])

        # Learned surrogate must outperform uniform baseline on held-out Spearman rho
        prim = analysis["metadata"]["primary_model"]
        dep_rho = analysis["models"][prim]["deployment_val_metrics"]["spearman_rho"]
        unif_rho = analysis["models"]["uniform_baseline"]["deployment_val_metrics"]["spearman_rho"]
        self.assertGreater(dep_rho, unif_rho)
        self.assertGreater(dep_rho, 0.90)

        out_dir = os.path.join(self.tmp_dir, "analysis")
        artifacts = save_surrogate_analysis_artifacts(analysis, out_dir)
        self.assertTrue(os.path.exists(artifacts["weights_json"]))
        self.assertTrue(os.path.exists(artifacts["analysis_json"]))
        self.assertTrue(os.path.exists(artifacts["report_md"]))
        with open(artifacts["weights_json"], "r", encoding="utf-8") as f:
            w_json = json.load(f)
            self.assertAlmostEqual(sum(w_json["recommended_weights"].values()), 1.0, places=4)

    def test_cuda_taylor_opacity_sensitivity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        monogs_root = os.path.join(REPO_ROOT, "system", "MonoGS")
        if monogs_root not in sys.path:
            sys.path.insert(0, monogs_root)
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

        device = torch.device("cuda")
        N = 100
        xyz = torch.zeros((N, 3), device=device, requires_grad=True)
        with torch.no_grad():
            xyz[:50, 0] = torch.linspace(-0.3, 0.3, 50, device=device)
            xyz[:50, 2] = 2.0
            # Place second half behind camera (off-screen)
            xyz[50:, 2] = -5.0

        features = torch.full((N, 1, 3), 0.6, device=device, requires_grad=True)
        scaling = torch.full((N, 3), 0.06, device=device, requires_grad=True)
        rotation = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(N, 1).requires_grad_(True)
        opacity = torch.full((N, 1), 0.7, device=device, requires_grad=True)

        fake_model = SimpleNamespace(
            active_sh_degree=0,
            max_sh_degree=0,
            get_xyz=xyz,
            get_features=features,
            get_scaling=scaling,
            get_rotation=rotation,
            get_opacity=opacity,
            get_covariance=lambda s=1.0: None,
        )

        proj = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.01, 1.0],
            [0.0, 0.0, -0.02, 0.0],
        ], device=device)
        gt_img = torch.ones((3, 64, 64), device=device)
        vp = SimpleNamespace(
            image_height=64,
            image_width=64,
            FoVx=1.35,
            FoVy=1.35,
            world_view_transform=torch.eye(4, device=device),
            full_proj_transform=proj,
            projection_matrix=proj,
            camera_center=torch.zeros(3, device=device),
            cam_rot_delta=torch.zeros(3, device=device, requires_grad=True),
            cam_trans_delta=torch.zeros(3, device=device, requires_grad=True),
            original_image=gt_img,
        )

        def mock_render(cam, pc, pipe, bg):
            settings = GaussianRasterizationSettings(
                image_height=cam.image_height,
                image_width=cam.image_width,
                tanfovx=0.8,
                tanfovy=0.8,
                bg=bg,
                scale_modifier=1.0,
                viewmatrix=cam.world_view_transform,
                projmatrix=cam.full_proj_transform,
                projmatrix_raw=cam.projection_matrix,
                sh_degree=pc.active_sh_degree,
                campos=cam.camera_center,
                prefiltered=False,
                debug=False,
            )
            rast = GaussianRasterizer(raster_settings=settings)
            screenspace = torch.zeros_like(pc.get_xyz, requires_grad=True)
            img, radii, depth, op, _ = rast(
                means3D=pc.get_xyz,
                means2D=screenspace,
                shs=pc.get_features,
                colors_precomp=None,
                opacities=pc.get_opacity,
                scales=pc.get_scaling,
                rotations=pc.get_rotation,
                cov3D_precomp=None,
                theta=cam.cam_rot_delta,
                rho=cam.cam_trans_delta,
            )
            return {"render": img, "depth": depth, "opacity": op, "radii": radii}

        def mock_loss(cfg, image, depth, viewpoint, op):
            return torch.abs(image - viewpoint.original_image).mean()

        y = compute_taylor_opacity_sensitivity(
            gaussians=fake_model,
            viewpoints=[vp],
            render_fn=mock_render,
            loss_fn=mock_loss,
            config={},
            pipeline_params=SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False),
            background=torch.zeros(3, device=device),
        )

        self.assertEqual(y.shape, (N,))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue((y >= 0.0).all())
        # Foreground points must have strictly positive Taylor sensitivity; behind-camera must be 0
        self.assertGreater(y[:50].mean().item(), 0.0)
        self.assertAlmostEqual(float(y[50:].abs().max().item()), 0.0, places=8)
        # Original parameter grads must remain untouched (None)
        self.assertIsNone(xyz.grad)
        self.assertIsNone(opacity.grad)
        self.assertIsNone(vp.cam_rot_delta.grad)

    def test_tum_dataset_start_end_slicing(self):
        tum_fr1 = os.path.join(REPO_ROOT, "datasets", "tum", "rgbd_dataset_freiburg1_desk")
        if not os.path.exists(tum_fr1):
            self.skipTest("TUM fr1_desk dataset not present")
        monogs_root = os.path.join(REPO_ROOT, "system", "MonoGS")
        if monogs_root not in sys.path:
            sys.path.insert(0, monogs_root)
        from utils.config_utils import load_config
        from utils.dataset import TUMDataset

        old_cwd = os.getcwd()
        try:
            os.chdir(monogs_root)
            cfg = load_config(os.path.join(monogs_root, "configs", "rgbd", "tum", "fr1_desk.yaml"))
            cfg["Dataset"]["dataset_path"] = tum_fr1
            cfg["Dataset"]["start_frame"] = 100
            cfg["Dataset"]["end_frame"] = 150
            ds = TUMDataset(SimpleNamespace(), tum_fr1, cfg)
            self.assertEqual(len(ds), 50)
        finally:
            os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
