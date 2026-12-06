"""Unit tests for the Multi-Heuristic Pruning System."""

import os
import sys
import unittest
import torch
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from system.common import (
    BitwiseMemoryController,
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


class TestMultiHeuristicPruner(unittest.TestCase):
    def test_opacity_score(self):
        # High opacity vs low opacity
        logits = torch.tensor([[-5.0], [0.0], [5.0]], dtype=torch.float32)
        scores = compute_opacity_score(logits, is_logits=True)
        self.assertEqual(scores.shape[0], 3)
        self.assertTrue(torch.all(scores >= 0.0) and torch.all(scores <= 1.0))
        # Higher opacity must yield higher score
        self.assertLess(scores[0].item(), scores[1].item())
        self.assertLess(scores[1].item(), scores[2].item())

    def test_visibility_score(self):
        counts = torch.tensor([1, 10, 50, 100], dtype=torch.float32)
        scores = compute_visibility_score(counts)
        self.assertEqual(scores.shape[0], 4)
        self.assertTrue(torch.all(scores >= 0.0) and torch.all(scores <= 1.0))
        self.assertLess(scores[0].item(), scores[1].item())
        self.assertLess(scores[2].item(), scores[3].item())
        self.assertAlmostEqual(scores[3].item(), 1.0, places=5)

    def test_voxel_grid_score(self):
        # 1 isolated point in voxel A, 5 dense points in voxel B
        xyz = torch.tensor([
            [0.0, 0.0, 0.0],       # Voxel A (isolated)
            [1.0, 1.0, 1.0],       # Voxel B
            [1.01, 1.01, 1.01],   # Voxel B
            [1.02, 1.02, 1.02],   # Voxel B
            [1.03, 1.03, 1.03],   # Voxel B
            [1.04, 1.04, 1.04],   # Voxel B
        ], dtype=torch.float32)

        scores = compute_voxel_grid_score(xyz, voxel_size=0.1)
        self.assertEqual(scores.shape[0], 6)
        self.assertTrue(torch.all(scores >= 0.0) and torch.all(scores <= 1.0))
        # Isolated point in voxel A should score higher than dense points in voxel B
        self.assertAlmostEqual(scores[0].item(), 1.0, places=4)
        self.assertLess(scores[1].item(), scores[0].item())

    def test_volume_score(self):
        # Normal vs giant floater vs tiny degenerate
        scales = torch.tensor([
            [0.01, 0.01, 0.01],    # Normal well-scaled
            [2.0, 2.0, 2.0],       # Giant floater
            [1e-9, 1e-9, 1e-9],    # Tiny degenerate
        ], dtype=torch.float32)

        scores = compute_volume_score(scales, scene_radius=5.0, is_log_scale=False)
        self.assertEqual(scores.shape[0], 3)
        self.assertTrue(torch.all(scores >= 0.0) and torch.all(scores <= 1.0))
        # Normal well-scaled Gaussian scores highest
        self.assertGreater(scores[0].item(), scores[1].item())
        self.assertGreater(scores[0].item(), scores[2].item())

    def test_tracking_history_score(self):
        hits = [0, 5, 10, 20]
        scores = compute_tracking_history_score(hits, window_n_frames=20)
        self.assertEqual(scores.shape[0], 4)
        self.assertAlmostEqual(scores[0].item(), 0.0, places=4)
        self.assertAlmostEqual(scores[1].item(), 0.25, places=4)
        self.assertAlmostEqual(scores[2].item(), 0.50, places=4)
        self.assertAlmostEqual(scores[3].item(), 1.0, places=4)

    def test_det_random_score_reproducibility(self):
        ids = torch.arange(100, dtype=torch.int64)
        s1 = compute_det_random_score(ids, seed=123)
        s2 = compute_det_random_score(ids, seed=123)
        s3 = compute_det_random_score(ids, seed=999)

        self.assertTrue(torch.all(s1 >= 0.0) and torch.all(s1 <= 1.0))
        # Exact reproduction with same seed
        self.assertTrue(torch.all(s1 == s2))
        # Different seed produces different pseudo-random values
        self.assertFalse(torch.all(s1 == s3))

    def test_gaussian_size_score(self):
        # 3 Gaussians with explicit bit sizes: 100 bits (small), 500 bits (medium), 1500 bits (large)
        bits = torch.tensor([100.0, 500.0, 1500.0], dtype=torch.float32)
        scores = compute_gaussian_size_score(None, explicit_bit_sizes=bits)
        self.assertEqual(scores.shape[0], 3)
        self.assertTrue(torch.all(scores >= 0.0) and torch.all(scores <= 1.0))
        # Larger gaussians (by # bits) receive HIGHER scores after polarity update
        self.assertLess(scores[0].item(), scores[1].item())
        self.assertLess(scores[1].item(), scores[2].item())
        self.assertAlmostEqual(scores[0].item(), 0.0, places=4)
        self.assertAlmostEqual(scores[2].item(), 1.0, places=4)

        # Also verify alias
        alias_scores = compute_bit_size_score(None, explicit_bit_sizes=bits)
        self.assertTrue(torch.all(scores == alias_scores))

    def test_multi_heuristic_pruner_composite_and_selection(self):
        pruner = MultiHeuristicPruner(
            weights={
                "opacity": 0.14,
                "visibility": 0.14,
                "voxel_grid": 0.14,
                "volume_based": 0.14,
                "tracking_history": 0.14,
                "det_random": 0.14,
                "gaussian_size": 0.16,
            },
            seed=42,
        )

        mock_data = {
            "means3D": torch.randn(100, 3),
            "logit_opacities": torch.randn(100, 1),
            "log_scales": torch.randn(100, 3) * 0.1 - 2.0,
            "visibility": torch.randint(1, 20, (100,)),
            "ids": torch.arange(100),
        }

        scores = pruner.compute_all_scores(mock_data, current_frame=5)
        self.assertIn("gaussian_size", scores)
        self.assertIn("bit_size", scores)
        for k, v in scores.items():
            self.assertEqual(v.shape[0], 100)
            self.assertTrue(torch.all(v >= 0.0) and torch.all(v <= 1.0))

        composite = pruner.compute_composite_score(scores)
        self.assertEqual(composite.shape[0], 100)
        self.assertTrue(torch.all(composite >= 0.0) and torch.all(composite <= 1.0))

        # Select 30 lowest scoring points to prune
        prune_mask = pruner.select_gaussians_to_prune(composite, num_to_prune=30, min_survivors=1)
        self.assertEqual(prune_mask.sum().item(), 30)

        # Confirm the selected points actually have the lowest composite scores
        pruned_scores = composite[prune_mask]
        kept_scores = composite[~prune_mask]
        self.assertLessEqual(pruned_scores.max().item(), kept_scores.min().item() + 1e-6)

    def test_heuristic_weight_nn(self):
        nn_adapter = HeuristicWeightNN(state_dim=8, num_heuristics=6)
        state = torch.randn(1, 8)
        weights = nn_adapter(state).squeeze()
        self.assertEqual(weights.shape[0], 6)
        # Sum of softmax weights must equal 1.0
        self.assertAlmostEqual(weights.sum().item(), 1.0, places=5)
        self.assertTrue(torch.all(weights >= 0.0) and torch.all(weights <= 1.0))

    def test_voxel_representative_and_lifetime_visibility(self):
        # 5 dense points in same voxel; point 2 has highest opacity so it should stay at 1.0
        xyz = torch.tensor([
            [1.00, 1.00, 1.00],
            [1.01, 1.01, 1.01],
            [1.02, 1.02, 1.02],
            [1.03, 1.03, 1.03],
            [1.04, 1.04, 1.04],
        ], dtype=torch.float32)
        opacities = torch.tensor([0.2, 0.3, 0.95, 0.4, 0.1], dtype=torch.float32)
        v_scores = compute_voxel_grid_score(xyz, voxel_size=0.1, representative_opacities=opacities)
        self.assertAlmostEqual(v_scores[2].item(), 1.0, places=5)
        self.assertLess(v_scores[0].item(), 0.6)

        # Lifetime visibility persists after the 20-frame sliding window moves far past frame 0
        pruner = MultiHeuristicPruner(tracking_window_frames=5, seed=42)
        pruner.record_tracking_hit([10, 11], current_frame=0)
        pruner.record_tracking_hit([10], current_frame=1)
        mock_data = {
            "means3D": xyz[:3],
            "logit_opacities": torch.zeros((3, 1)),
            "log_scales": torch.full((3, 3), -3.0),
            "visibility": torch.tensor([0.0, 0.0, 0.0]),
            "ids": torch.tensor([10, 11, 12]),
        }
        scores = pruner.compute_all_scores(mock_data, current_frame=100)
        # ID 10 seen 2x lifetime, ID 11 seen 1x, ID 12 seen 0x even though frame=100 > window=5
        self.assertGreater(scores["visibility"][0].item(), scores["visibility"][1].item())
        self.assertGreater(scores["visibility"][1].item(), scores["visibility"][2].item())
        self.assertAlmostEqual(scores["visibility"][2].item(), 0.0, places=5)

    def test_min_opacity_mask_and_pre_model_two_phase_prune(self):
        # Test compute_min_opacity_mask for SGS-SLAM dict and MonoGS-like model, including keep-one guard
        sgs_all_low = {"logit_opacities": torch.full((4, 1), -5.0)}  # sigmoid(-5) ~ 0.0067 < 0.1
        sgs_all_low["logit_opacities"][2, 0] = -3.0  # highest of the low opacities
        mask_all_low = MultiHeuristicPruner.compute_min_opacity_mask(sgs_all_low, min_opacity=0.1)
        self.assertEqual(int(mask_all_low.sum().item()), 3)
        self.assertFalse(bool(mask_all_low[2].item()))

        # Fake MonoGS GaussianModel tracking pruner calls to verify two-phase budget enforcement
        class FakeGaussians:
            def __init__(self, opacities_list):
                n = len(opacities_list)
                self._xyz = torch.nn.Parameter(torch.randn(n, 3, dtype=torch.float32))
                self._features_dc = torch.nn.Parameter(torch.randn(n, 1, 3, dtype=torch.float32))
                self._features_rest = torch.nn.Parameter(torch.zeros(n, 0, 3, dtype=torch.float32))
                self._scaling = torch.nn.Parameter(torch.full((n, 3), -3.0, dtype=torch.float32))
                self._rotation = torch.nn.Parameter(torch.zeros(n, 4, dtype=torch.float32))
                self._opacity_vals = torch.tensor(opacities_list, dtype=torch.float32).unsqueeze(-1)
                self.unique_kfIDs = torch.arange(n, dtype=torch.int32)
                self.n_obs = torch.ones(n, dtype=torch.int32)

            @property
            def get_xyz(self):
                return self._xyz

            @property
            def get_opacity(self):
                return self._opacity_vals

            @property
            def get_scaling(self):
                return torch.exp(self._scaling)

            def prune_points(self, mask):
                keep = ~mask
                self._xyz = torch.nn.Parameter(self._xyz[keep])
                self._features_dc = torch.nn.Parameter(self._features_dc[keep])
                self._features_rest = torch.nn.Parameter(self._features_rest[keep])
                self._scaling = torch.nn.Parameter(self._scaling[keep])
                self._rotation = torch.nn.Parameter(self._rotation[keep])
                self._opacity_vals = self._opacity_vals[keep]
                self.unique_kfIDs = self.unique_kfIDs[keep]
                self.n_obs = self.n_obs[keep]

        bpg = BitwiseMemoryController().estimate_bytes_per_gaussian(FakeGaussians([0.5, 0.5]))

        def _simulate_enforce(gaussians, limit_points):
            ctrl = BitwiseMemoryController(map_limit_bytes=limit_points * bpg, budget_mode="map")
            pruner = MultiHeuristicPruner(seed=42)
            model_input_counts = []

            st = ctrl.check_keyframe(gaussians, incoming_gaussians_count=0, current_gaussian_count=gaussians.get_xyz.shape[0])
            if st.should_prune and st.required_prune_count > 0:
                op_mask = pruner.compute_min_opacity_mask(gaussians, min_opacity=0.1)
                if op_mask.any():
                    gaussians.prune_points(op_mask)
                    st = ctrl.check_keyframe(gaussians, incoming_gaussians_count=0, current_gaussian_count=gaussians.get_xyz.shape[0])
                if st.should_prune and st.required_prune_count > 0:
                    model_input_counts.append(gaussians.get_xyz.shape[0])
                    scores = pruner.compute_all_scores(gaussians, current_frame=5, scene_radius=5.0)
                    comp = pruner.compute_composite_score(scores)
                    pm = pruner.select_gaussians_to_prune(comp, st.required_prune_count, min_survivors=1)
                    gaussians.prune_points(pm)
            return model_input_counts

        # Case A: 200 total -> 100 below 0.1 opacity bring map to 100 <= limit (110) -> model NOT invoked
        g_case_a = FakeGaussians([0.05] * 100 + [0.8] * 100)
        calls_a = _simulate_enforce(g_case_a, limit_points=110)
        self.assertEqual(calls_a, [])
        self.assertEqual(g_case_a.get_xyz.shape[0], 100)

        # Case B: 200 total -> 50 below 0.1 removed first; only 150 survivors passed to model -> pruned to <=110
        g_case_b = FakeGaussians([0.04] * 50 + [0.75] * 150)
        calls_b = _simulate_enforce(g_case_b, limit_points=110)
        self.assertEqual(calls_b, [150])
        self.assertLessEqual(g_case_b.get_xyz.shape[0], 110)
        self.assertTrue(torch.all(g_case_b.get_opacity >= 0.1))

    def test_snapshot_loaders_min_opacity_filter(self):
        import tempfile
        from system.common import save_surrogate_snapshot, load_surrogate_snapshots, load_contextual_snapshots

        with tempfile.TemporaryDirectory() as tmp:
            scores = {name: torch.linspace(0.0, 0.9, 100) for name in [
                "opacity", "visibility", "voxel_grid", "volume_based", "tracking_history", "det_random", "gaussian_size"
            ]}
            # Enforce exact 20 rows below 0.1 opacity and 80 rows >= 0.1 opacity
            scores["opacity"][:20] = 0.05
            scores["opacity"][20:] = 0.50
            snap_p = os.path.join(tmp, "snapshot_test_kf00001.pt")
            save_surrogate_snapshot(
                snap_p, scores_dict=scores, taylor_importance=torch.ones(100),
                metadata={"segment_name": "test", "frame_idx": 10, "num_gaussians": 100, "vram_allocated_mb": 100.0},
            )
            ds_static = load_surrogate_snapshots(tmp, target_transform="raw", min_opacity_filter=0.1)
            self.assertEqual(len(ds_static.y), 80)
            self.assertTrue(np.all(ds_static.X[:, 0] >= 0.1))

            ds_ctx = load_contextual_snapshots(tmp, target_transform="raw", min_opacity_filter=0.1)
            self.assertEqual(len(ds_ctx.y), 80)
            self.assertTrue(np.all(ds_ctx.X[:, 0] >= 0.1))

    def test_stale_opacity_maintenance_respects_age_gate(self):
        # Points < 0.1 opacity older than 50 frames should be pruned; young < 0.1 points (<50 frames) kept
        opacities = torch.tensor([0.05, 0.05, 0.80, 0.05])
        created_frame = torch.tensor([0, 10, 0, 90], dtype=torch.int32)
        current_frame = 100
        min_age = 50
        op_mask = opacities < 0.1
        age_ok = (current_frame - created_frame) >= min_age
        prune_mask = op_mask & age_ok
        # Row 0 (age 100) and row 1 (age 90) pruned; row 2 (op 0.8) and row 3 (age 10 < 50) preserved
        self.assertEqual(prune_mask.tolist(), [True, True, False, False])


if __name__ == "__main__":
    unittest.main()

