"""CPU checks for the paired-trial evidence contract."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.regrading_online import CSV_METRICS, collect, summary


class PairedEvidenceTest(unittest.TestCase):
    def test_failure_and_missing_rows_stay_out_of_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in range(3):
                seed_dir = root / f"seed_{seed}"
                seed_dir.mkdir()
                with (seed_dir / "benchmark_results.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=[
                        "dataset", "memory_mode", "vram_limit_gb", "status", *CSV_METRICS])
                    writer.writeheader()
                    for mode in ("custom", "mlp"):
                        status = "OOM_Crash" if seed == 2 and mode == "mlp" else "Success"
                        metrics = dict.fromkeys(CSV_METRICS, 1.0)
                        metrics["psnr"] = 20 + (seed + 1 if mode == "mlp" else 0)
                        writer.writerow(dict(dataset="fr1_desk", memory_mode=mode,
                                             vram_limit_gb=0.5, status=status, **metrics))
                        if status == "Success":
                            run = seed_dir / f"MonoGS_fr1_desk_{mode}_0.5GB"
                            (run / "plot").mkdir(parents=True)
                            (run / "psnr" / "before_opt").mkdir(parents=True)
                            for file, value in {
                                "run_status.json": {"status": "completed"},
                                "online_summary.json": {"frames": 6, "expected_frames": 6, "online_runtime_s": 1},
                                "plot/trj_fixed_final.json": {"trj_id": list(range(6))},
                                "psnr/before_opt/final_result.json": {"view_ids": [0, 5]},
                            }.items():
                                (run / file).write_text(json.dumps(value), encoding="utf-8")
                            (run / "telemetry_backend_1.csv").write_text(
                                "event,policy_wall_ms\n" +
                                ("custom_memory_prune,4.2\n" if mode == "mlp" else ""),
                                encoding="utf-8")
            cases = collect(root, [0, 1, 2, 3], ["fr1_desk"], ["custom", "mlp"], [0.5])
            report = cases[0]
            self.assertTrue(report["fixed_ids_match_across_completed_runs"])
            self.assertEqual(report["mlp_minus_linear"]["seeds"], [0, 1])
            self.assertEqual(report["mlp_minus_linear"]["metrics"]["psnr"]["mean"], 1.5)
            self.assertEqual(report["mlp_minus_linear"]["metrics"]["threshold_ranker_prune_p95_ms"]["n"], 0)
            self.assertEqual(report["arms"]["mlp"]["trials"][2]["status"], "OOM_Crash")
            self.assertEqual(report["arms"]["mlp"]["trials"][3]["status"], "missing")

    def test_t_interval_requires_repeated_trials(self):
        self.assertIsNone(summary([2.0])["t95_ci"])
        result = summary([1, 2, 3])
        self.assertEqual(result["mean"], 2)
        self.assertEqual(result["sample_sd"], 1)
        self.assertLess(result["t95_ci"][0], 0)
        self.assertGreater(result["t95_ci"][1], 4)


if __name__ == "__main__":
    unittest.main()
