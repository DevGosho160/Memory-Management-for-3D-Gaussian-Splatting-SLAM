"""Unit and integration tests for FT-Transformer, SHAP/IG analysis, 2-layer MLP distillation, and plotting."""

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from system.common import (
    MultiHeuristicPruner,
    compute_context_feature_vector,
    load_contextual_snapshots,
    load_distilled_mlp,
    save_surrogate_snapshot,
    save_transformer_analysis_artifacts,
    train_and_analyze_transformer_and_mlp,
)
from system.common.surrogate_trainer import HEURISTIC_NAMES
import run_experiments


class TestTransformerPruner(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="ft_transformer_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_ft_transformer_attribution_distillation_and_live_pruner(self):
        rng = np.random.default_rng(7)
        snap_dir = os.path.join(self.tmp_dir, "snapshots")
        os.makedirs(snap_dir, exist_ok=True)

        # Provide sibling collection_summary.json so vram_limit_gb inference is exercised
        with open(os.path.join(self.tmp_dir, "collection_summary.json"), "w", encoding="utf-8") as f:
            json.dump([
                {"segment_name": "seg_a", "vram_limit_gb": 4.0},
                {"segment_name": "seg_b", "vram_limit_gb": 4.0},
                {"segment_name": "seg_c", "vram_limit_gb": 4.0},
                {"segment_name": "seg_d", "vram_limit_gb": 4.0},
            ], f)

        # Create 8 snapshots across 4 segments with non-linear interaction:
        # opacity * (0.4 + memory_fullness) + 0.8 * visibility + 0.5 * opacity * tracking_history
        segs = ["seg_a", "seg_a", "seg_b", "seg_b", "seg_c", "seg_c", "seg_d", "seg_d"]
        for idx, seg in enumerate(segs):
            n = 600
            scores_np = rng.uniform(0.0, 1.0, size=(n, len(HEURISTIC_NAMES))).astype(np.float32)
            vram_mb = 400.0 + idx * 450.0
            mem_full = vram_mb / (4.0 * 1024.0)
            y_true = (
                2.5 * scores_np[:, 0] * (0.4 + mem_full)   # opacity x memory_fullness
                + 1.6 * scores_np[:, 1]                    # visibility
                + 1.2 * (scores_np[:, 0] * scores_np[:, 4]) # opacity x tracking_history interaction
                + rng.normal(0.0, 0.03, size=n)
            )
            y_true = np.maximum(0.0, y_true).astype(np.float32)
            scores_dict = {h: torch.from_numpy(scores_np[:, j]) for j, h in enumerate(HEURISTIC_NAMES)}
            save_surrogate_snapshot(
                os.path.join(snap_dir, f"snapshot_{seg}_kf{idx:05d}.pt"),
                scores_dict=scores_dict,
                taylor_importance=torch.from_numpy(y_true),
                metadata={
                    "dataset": "synth",
                    "segment_name": seg,
                    "frame_idx": (idx + 1) * 150,
                    "num_gaussians": 20000 + idx * 10000,
                    "vram_allocated_mb": vram_mb,
                },
            )

        ds = load_contextual_snapshots(snap_dir, max_samples_per_snapshot=600, target_transform="raw", seed=42)
        self.assertEqual(ds.X.shape[1], len(HEURISTIC_NAMES) + 3)

        result = train_and_analyze_transformer_and_mlp(
            dataset=ds,
            val_fraction=0.25,
            seed=42,
            ft_epochs=6,
            ft_d_token=24,
            ft_n_heads=4,
            ft_n_layers=2,
            ft_batch_size=512,
            mlp_hidden_dim=32,
            mlp_epochs=10,
            n_attr_samples=256,
            n_shap_permutations=12,
            device=torch.device("cpu"),
        )

        # Verify teacher and distilled student strongly beat random/uniform and closely align
        ft_rho = result["models"]["ft_transformer"]["spearman_rho"]
        mlp_rho = result["models"]["distilled_2layer_mlp"]["spearman_rho"]
        self.assertGreater(ft_rho, 0.85)
        self.assertGreater(mlp_rho, 0.85)
        self.assertGreater(result["distillation"]["fidelity_spearman"], 0.90)

        # Noise feature (det_random) must rank below informative heuristics in SHAP share
        shares = {r["feature"]: r["shap_share_pct"] for r in result["attribution_ranking"]}
        self.assertGreater(shares["opacity"], shares["det_random"])
        self.assertGreater(shares["visibility"], shares["det_random"])

        out_dir = os.path.join(self.tmp_dir, "ft_analysis")
        live_mlp_path = os.path.join(self.tmp_dir, "distilled_pruner_mlp.pt")
        artifacts = save_transformer_analysis_artifacts(result, out_dir, repo_default_mlp_path=live_mlp_path)
        self.assertTrue(os.path.exists(artifacts["report_md"]))
        self.assertTrue(os.path.exists(artifacts["analysis_json"]))
        self.assertTrue(os.path.exists(live_mlp_path))

        # Verify live MultiHeuristicPruner scoring & selection using saved 2-layer MLP
        loaded_mlp, meta = load_distilled_mlp(live_mlp_path, device="cpu")
        self.assertEqual(meta["feature_names"], ds.feature_names)
        pruner = MultiHeuristicPruner(seed=42, mlp_model=loaded_mlp)

        sample_scores = {h: torch.rand(120, dtype=torch.float32) for h in HEURISTIC_NAMES}
        ctx_vec = compute_context_feature_vector(memory_fullness=0.92, num_gaussians=80000, frame_idx=400)
        ctx = {
            "memory_fullness": float(ctx_vec[0]),
            "map_size_norm": float(ctx_vec[1]),
            "trajectory_progress": float(ctx_vec[2]),
        }
        comp = pruner.compute_composite_score(sample_scores, context_features=ctx)
        self.assertEqual(comp.shape, (120,))
        self.assertTrue(torch.isfinite(comp).all())
        mask = pruner.select_gaussians_to_prune(comp, num_to_prune=30, min_survivors=10)
        self.assertEqual(int(mask.sum().item()), 30)

    def test_run_experiments_comparison_artifacts_with_mlp(self):
        out_root = os.path.join(self.tmp_dir, "bench")
        results = [
            {"system": "MonoGS", "dataset": "fr1_desk", "memory_mode": "none", "vram_limit_gb": 2.0, "status": "OOM_Crash", "wall_time_s": 100.0, "ate_rmse_m": None, "psnr": None, "ssim": None, "lpips": None, "peak_vram_mb": 2040.0, "fps": None, "final_gaussians": None, "final_map_bits": None, "pruned_gaussians": 0, "pruned_size_mb": 0.0},
            {"system": "MonoGS", "dataset": "fr1_desk", "memory_mode": "custom", "vram_limit_gb": 2.0, "status": "Success", "wall_time_s": 220.0, "ate_rmse_m": 0.021, "psnr": 21.5, "ssim": 0.78, "lpips": 0.25, "peak_vram_mb": 1400.0, "fps": 2.4, "final_gaussians": 60000, "final_map_bits": 107520000, "pruned_gaussians": 180000, "pruned_size_mb": 40.0},
            {"system": "MonoGS", "dataset": "fr1_desk", "memory_mode": "mlp", "vram_limit_gb": 2.0, "status": "Success", "wall_time_s": 225.0, "ate_rmse_m": 0.018, "psnr": 22.3, "ssim": 0.80, "lpips": 0.23, "peak_vram_mb": 1350.0, "fps": 2.3, "final_gaussians": 58000, "final_map_bits": 103936000, "pruned_gaussians": 185000, "pruned_size_mb": 41.2},
            {"system": "MonoGS", "dataset": "fr1_desk", "memory_mode": "upstream", "vram_limit_gb": 2.0, "status": "Success", "wall_time_s": 210.0, "ate_rmse_m": 0.019, "psnr": 22.0, "ssim": 0.79, "lpips": 0.24, "peak_vram_mb": 1500.0, "fps": 2.5, "final_gaussians": 62000, "final_map_bits": 111104000, "pruned_gaussians": 140000, "pruned_size_mb": 30.0},
            {"system": "MonoGS", "dataset": "fr1_desk", "memory_mode": "custom", "vram_limit_gb": 4.0, "status": "Success", "wall_time_s": 215.0, "ate_rmse_m": 0.019, "psnr": 21.9, "ssim": 0.79, "lpips": 0.24, "peak_vram_mb": 1620.0, "fps": 2.6, "final_gaussians": 64000, "final_map_bits": 114688000, "pruned_gaussians": 150000, "pruned_size_mb": 33.4},
            {"system": "MonoGS", "dataset": "fr1_desk", "memory_mode": "mlp", "vram_limit_gb": 4.0, "status": "Success", "wall_time_s": 218.0, "ate_rmse_m": 0.016, "psnr": 22.7, "ssim": 0.81, "lpips": 0.22, "peak_vram_mb": 1580.0, "fps": 2.5, "final_gaussians": 61000, "final_map_bits": 109312000, "pruned_gaussians": 155000, "pruned_size_mb": 34.5},
            {"system": "MonoGS", "dataset": "fr1_desk", "memory_mode": "upstream", "vram_limit_gb": 4.0, "status": "Success", "wall_time_s": 205.0, "ate_rmse_m": 0.018, "psnr": 22.4, "ssim": 0.80, "lpips": 0.23, "peak_vram_mb": 1700.0, "fps": 2.7, "final_gaussians": 66000, "final_map_bits": 118272000, "pruned_gaussians": 120000, "pruned_size_mb": 26.0},
        ]
        run_experiments.generate_comparison_artifacts(out_root, results)

        self.assertTrue(os.path.exists(os.path.join(out_root, "comparison_summary.json")))
        md_path = os.path.join(out_root, "comparison_summary.md")
        self.assertTrue(os.path.exists(md_path))
        with open(md_path, "r", encoding="utf-8") as f:
            md_txt = f.read()
        self.assertIn("**MLP**", md_txt)
        self.assertIn("Final Map (Mbits)", md_txt)
        for p_suffix in ["vram_comparison.png", "ate_comparison.png", "psnr_comparison.png", "fps_comparison.png", "pruning_comparison.png", "final_map_size_comparison.png", "map_size_vs_fps_comparison.png"]:
            self.assertTrue(os.path.exists(os.path.join(out_root, "comparison_plots", f"MonoGS_fr1_desk_{p_suffix}")))


if __name__ == "__main__":
    unittest.main()
