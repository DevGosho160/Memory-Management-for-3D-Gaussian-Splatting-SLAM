"""Recompute descriptive differences from the original report's rounded Table III."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "docs" / "regrading"


def main():
    with (HERE / "table_iii_reported.csv").open(newline="", encoding="utf-8") as stream:
        rows = {(row["budget_gib"], row["mode"]): row for row in csv.DictReader(stream)}
    columns = ("ate_cm", "psnr_db", "ssim", "lpips", "peak_allocated_mib", "final_gaussians", "online_fps")
    differences = {}
    for budget in ("0.25", "0.50", "1.00"):
        linear, learned = (rows[budget, policy] for policy in ("custom", "mlp"))
        differences[budget] = {key: round(float(learned[key]) - float(linear[key]), 6) for key in columns}
        differences[budget]["ate_mm"] = round(10 * differences[budget].pop("ate_cm"), 3)
    upstream = rows["1.00", "upstream"]
    bundle = {}
    for policy in ("custom", "mlp"):
        trial = rows["1.00", policy]
        bundle[policy] = {
            "psnr_gain_db": round(float(trial["psnr_db"]) - float(upstream["psnr_db"]), 2),
            "peak_allocated_reduction_pct": round(
                100 * (1 - float(trial["peak_allocated_mib"]) / float(upstream["peak_allocated_mib"])), 2),
            "lpips_reduction_pct": round(100 * (1 - float(trial["lpips"]) / float(upstream["lpips"])), 2),
            "fps_change_pct": round(100 * (float(trial["online_fps"]) / float(upstream["online_fps"]) - 1), 2),
            "final_row_ratio": round(float(trial["final_gaussians"]) / float(upstream["final_gaussians"]), 2),
            "ate_delta_mm": round(10 * (float(trial["ate_cm"]) - float(upstream["ate_cm"])), 3),
        }
    stages = {"0.25": {"custom": (290452, 237281), "mlp": (301969, 199608)},
              "0.50": {"custom": (179278, 86039), "mlp": (183158, 83404)}}
    phase = {cap: {mode: round(100 * a / (a + b), 2) for mode, (a, b) in arms.items()}
             for cap, arms in stages.items()}
    print(json.dumps({"scope": "descriptive arithmetic from rounded published values, one trial per cell",
                      "mlp_minus_linear": differences, "bundle_vs_reported_upstream_1_gib": bundle,
                      "opacity_prefilter_share_of_two_phase_evictions_pct": phase}, indent=2))


if __name__ == "__main__":
    main()
