"""Unit tests for the Bitwise Memory Controller."""

import os
import sys
import unittest
from unittest.mock import patch
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from system.common import BitwiseMemoryController, compute_scaled_map_limit_mb


class DummyMonoGSModel:
    """Mock GaussianModel with parameters for testing."""
    def __init__(self, num_points=1000):
        self._xyz = torch.nn.Parameter(torch.randn(num_points, 3, dtype=torch.float32))
        self._features_dc = torch.nn.Parameter(torch.randn(num_points, 1, 3, dtype=torch.float32))
        self._features_rest = torch.nn.Parameter(torch.zeros(num_points, 0, 3, dtype=torch.float32))
        self._scaling = torch.nn.Parameter(torch.randn(num_points, 3, dtype=torch.float32))
        self._rotation = torch.nn.Parameter(torch.randn(num_points, 4, dtype=torch.float32))
        self._opacity = torch.nn.Parameter(torch.randn(num_points, 1, dtype=torch.float32))

    @property
    def get_xyz(self):
        return self._xyz


class TestBitwiseMemoryController(unittest.TestCase):
    def test_estimate_bytes_per_gaussian(self):
        controller = BitwiseMemoryController(vram_limit_bytes=1000000)
        model = DummyMonoGSModel(num_points=500)
        bpg = controller.estimate_bytes_per_gaussian(model)
        self.assertGreater(bpg, 100)
        self.assertIsInstance(bpg, int)

    def test_estimate_bytes_sgs_params(self):
        controller = BitwiseMemoryController(vram_limit_bytes=1000000)
        params = {
            "means3D": torch.randn(200, 3),
            "rgb_colors": torch.randn(200, 3),
            "unnorm_rotations": torch.randn(200, 4),
            "logit_opacities": torch.randn(200, 1),
            "log_scales": torch.randn(200, 3),
        }
        bpg = controller.estimate_bytes_per_gaussian(params)
        self.assertGreater(bpg, 100)

    def test_check_keyframe_under_budget(self):
        # 100 GB limit -> never should prune
        controller = BitwiseMemoryController(vram_limit_gb=100.0)
        model = DummyMonoGSModel(num_points=100)
        status = controller.check_keyframe(model, incoming_gaussians_count=50, current_gaussian_count=100)
        self.assertFalse(status.should_prune)
        self.assertEqual(status.required_prune_count, 0)
        self.assertEqual(status.incoming_gaussians_count, 50)

    def test_check_keyframe_over_budget(self):
        # Very tiny limit (e.g. 100 bytes) -> must trigger pruning
        controller = BitwiseMemoryController(vram_limit_bytes=100, headroom_fraction=0.0)
        model = DummyMonoGSModel(num_points=500)
        status = controller.check_keyframe(model, incoming_gaussians_count=100, current_gaussian_count=500)
        self.assertTrue(status.should_prune)
        self.assertGreater(status.required_prune_count, 0)
        self.assertLessEqual(status.required_prune_count, 499)

    def test_no_limit_configured(self):
        controller = BitwiseMemoryController(vram_limit_bytes=None)
        model = DummyMonoGSModel(num_points=100)
        status = controller.check_keyframe(model, incoming_gaussians_count=200)
        self.assertFalse(status.should_prune)
        self.assertEqual(status.required_prune_count, 0)

    def test_map_budget_mode_incoming_plus_map_limit(self):
        model = DummyMonoGSModel(num_points=100)
        bpg = BitwiseMemoryController().estimate_bytes_per_gaussian(model)
        # Allow exactly 120 Gaussians in the map (including incoming)
        limit_bytes = 120 * bpg
        controller = BitwiseMemoryController(map_limit_bytes=limit_bytes, budget_mode="map")

        # 100 + 20 = 120 <= 120 -> no pruning
        s_ok = controller.check_keyframe(model, incoming_gaussians_count=20, current_gaussian_count=100)
        self.assertEqual(s_ok.budget_mode, "map")
        self.assertEqual(s_ok.map_max_limit_bytes, limit_bytes)
        self.assertFalse(s_ok.should_prune)
        self.assertEqual(s_ok.required_prune_count, 0)

        # 100 + 50 = 150 > 120 -> must prune exactly 30 weak Gaussians so (100-30)+50 <= 120
        s_over = controller.check_keyframe(model, incoming_gaussians_count=50, current_gaussian_count=100)
        self.assertEqual(s_over.budget_mode, "map")
        self.assertEqual(s_over.map_max_limit_bytes, limit_bytes)
        self.assertTrue(s_over.should_prune)
        self.assertEqual(s_over.required_prune_count, 30)
        remaining_after = 100 - s_over.required_prune_count + 50
        self.assertLessEqual(remaining_after * bpg, limit_bytes)

    def test_vram_mode_min_map_survivors_floor(self):
        controller = BitwiseMemoryController(
            vram_limit_bytes=1024 * 1024 * 1024,
            headroom_fraction=0.08,
            min_map_survivors=2000,
            budget_mode="vram",
        )
        # Simulate fixed runtime overhead pushing allocated near limit even with 2500 Gaussians
        controller.get_current_vram_bytes = lambda: int(0.95 * 1024 * 1024 * 1024)
        model = DummyMonoGSModel(num_points=2500)
        status = controller.check_keyframe(model, incoming_gaussians_count=500, current_gaussian_count=2500)
        self.assertTrue(status.should_prune)
        self.assertLessEqual(2500 - status.required_prune_count, 2500)
        self.assertGreaterEqual(2500 - status.required_prune_count, 2000)

    def test_default_headroom_triggers_before_85_percent(self):
        limit = 1024 * 1024 * 1024
        controller = BitwiseMemoryController(vram_limit_bytes=limit, budget_mode="vram")
        self.assertAlmostEqual(controller.headroom_fraction, 0.22)
        controller.get_current_vram_bytes = lambda: int(0.85 * limit)
        model = DummyMonoGSModel(num_points=5000)
        status = controller.check_keyframe(model, incoming_gaussians_count=500, current_gaussian_count=5000)
        self.assertTrue(status.should_prune)
        self.assertGreater(status.required_prune_count, 0)

    def test_vram_mode_reserved_tracking_and_cache_flush(self):
        limit = 1024 * 1024 * 1024
        controller = BitwiseMemoryController(
            vram_limit_bytes=limit,
            headroom_fraction=0.22,
            budget_mode="vram",
            device=torch.device("cuda:0"),
        )
        model = DummyMonoGSModel(num_points=5000)

        # Case A: reserved is above limit due to reclaimable cache, empty_cache drops it -> no prune
        state = {"alloc": int(0.60 * limit), "res": int(0.90 * limit), "flushed": 0}

        def fake_empty_cache():
            state["flushed"] += 1
            state["res"] = int(0.65 * limit)

        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.memory_allocated", side_effect=lambda _d: state["alloc"]), \
             patch("torch.cuda.memory_reserved", side_effect=lambda _d: state["res"]), \
             patch("torch.cuda.empty_cache", side_effect=fake_empty_cache):
            status_reclaimed = controller.check_keyframe(model, incoming_gaussians_count=500, current_gaussian_count=5000)
        self.assertEqual(state["flushed"], 1)
        self.assertFalse(status_reclaimed.should_prune)

        # Case B: fragmented reserved stays above effective limit after empty_cache -> prune
        state_frag = {"alloc": int(0.60 * limit), "res": int(0.90 * limit), "flushed": 0}

        def fake_empty_cache_frag():
            state_frag["flushed"] += 1

        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.memory_allocated", side_effect=lambda _d: state_frag["alloc"]), \
             patch("torch.cuda.memory_reserved", side_effect=lambda _d: state_frag["res"]), \
             patch("torch.cuda.empty_cache", side_effect=fake_empty_cache_frag):
            status_frag = controller.check_keyframe(model, incoming_gaussians_count=500, current_gaussian_count=5000)
        self.assertEqual(state_frag["flushed"], 1)
        self.assertTrue(status_frag.should_prune)
        self.assertEqual(status_frag.current_vram_bytes, int(0.90 * limit))
        self.assertGreater(status_frag.required_prune_count, 0)

    def test_scaled_map_limit_default_formula_and_controller_auto_mode(self):
        expected_floor_mb = (150.0 * 1_000_000.0) / (8.0 * (1024.0 ** 2))
        # With default base_overhead_mb=200.0:
        # 0.25 GB (256 MB) -> max(0.1 * (256 - 200) = 5.6, 17.88) = 17.88 MB (150 Mbits floor)
        self.assertAlmostEqual(compute_scaled_map_limit_mb(0.25), expected_floor_mb, places=5)
        # 0.5 GB (512 MB) -> 0.1 * (512 - 200) = 31.2 MB
        self.assertAlmostEqual(compute_scaled_map_limit_mb(0.5), 31.2, places=5)
        # 1.0 GB (1024 MB) -> 0.1 * (1024 - 200) = 82.4 MB
        self.assertAlmostEqual(compute_scaled_map_limit_mb(1.0), 82.4, places=5)
        # With base_overhead_mb=0.0: pure 0.1x VRAM scale above floor
        self.assertAlmostEqual(compute_scaled_map_limit_mb(0.25, base_overhead_mb=0.0), 25.6, places=5)
        # Explicit override wins; <=0 scale disables map scaling
        self.assertAlmostEqual(compute_scaled_map_limit_mb(1.0, explicit_map_limit_mb=12.0), 12.0, places=5)
        self.assertIsNone(compute_scaled_map_limit_mb(1.0, map_limit_scale=0.0))

        # Controller with map_limit_scale auto-selects "map" mode and defaults to 0.85 hysteresis
        ctrl = BitwiseMemoryController(vram_limit_gb=0.25, map_limit_scale=0.1, min_map_limit_mbits=150.0)
        self.assertEqual(ctrl.budget_mode, "map")
        self.assertAlmostEqual(ctrl.map_low_watermark_fraction, 0.85)
        self.assertAlmostEqual(ctrl.map_limit_bytes / (1024.0 ** 2), expected_floor_mb, places=2)

    def test_map_hysteresis_high_and_low_watermarks(self):
        model = DummyMonoGSModel(num_points=100)
        bpg = BitwiseMemoryController().estimate_bytes_per_gaussian(model)
        # High watermark = 100 points, low watermark = 0.85 -> 85 points
        ctrl = BitwiseMemoryController(
            map_limit_bytes=100 * bpg,
            budget_mode="map",
            map_low_watermark_fraction=0.85,
        )
        # At 95 points (between low 85% and high 100%): do NOT prune
        s_mid = ctrl.check_keyframe(model, incoming_gaussians_count=0, current_gaussian_count=95)
        self.assertFalse(s_mid.should_prune)
        self.assertEqual(s_mid.required_prune_count, 0)

        # At 101 points (crossed high watermark): prune down to 85 points (16 pruned)
        s_high = ctrl.check_keyframe(model, incoming_gaussians_count=0, current_gaussian_count=101)
        self.assertTrue(s_high.should_prune)
        self.assertEqual(s_high.required_prune_count, 16)


if __name__ == "__main__":
    unittest.main()

