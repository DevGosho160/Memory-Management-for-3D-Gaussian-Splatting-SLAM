"""Build the supplemental tables from archived metrics, without running SLAM."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "regrading"
MIB = 1024**2


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recover_replica(root):
    """Extract lightweight, traceable metrics from the earlier Replica results tree."""
    sources = {}

    def source(rel):
        path = root / rel
        sources[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    office = "retention_pilot_2026-10-01-02-41-28/summary.csv"
    with source(office).open(newline="", encoding="utf-8") as stream:
        office_runs = list(csv.DictReader(stream))
    room = "lgr_initial/online_room0_prefix100/summary.json"
    online = read_json(source(room))
    if isinstance(online["reference"], list):
        room_runs = online["reference"] + online["budgeted"]
    else:
        room_runs = [online["reference"]] + online["budgeted"]

    def online_metrics(run):
        keep = ("policy", "completion", "frames", "fixed_ate_rmse", "psnr", "ssim", "lpips",
                "runtime_s", "backend_peak_allocated_bytes", "final_rows", "max_live_rows",
                "row_ceiling", "row_violations", "rendering_ids")
        return {key: run.get(key) for key in keep}

    v2 = "lgr_v2_2026-11-18"
    verification = read_json(source(f"{v2}/final_verification.json"))
    fixed = []
    for scene in ("room1", "office2"):
        for seed in range(3):
            rel = f"{v2}/test_{scene}_seed_{seed}/analysis.csv"
            with source(rel).open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            expected = {"random", "opacity", "original_lgr", "original_no_neighbor",
                        "corrected_lgr", "multitask_lgr", "optimized_lgr"}
            if len(rows) != 7 or {r["arm"] for r in rows} != expected:
                raise ValueError(f"Unexpected run arms in {rel}")
            for key in ("initialization_hash", "schedule_hash", "max_rows", "optimizer_steps"):
                if len({r[key] for r in rows}) != 1 or not rows[0][key]:
                    raise ValueError(f"Unmatched {key} in {rel}")
            if any(int(r["row_violations"]) or int(r["max_rows"]) > 40000 for r in rows):
                raise ValueError(f"Row cap violation in {rel}")
            keys = ("arm", "probe_translation_rmse_m", "final_psnr", "final_ssim", "final_lpips",
                    "mapping_cuda_peak_allocated_bytes", "max_rows", "optimizer_steps",
                    "initialization_hash", "schedule_hash", "row_violations")
            fixed.extend(dict(scene=scene, seed=seed, **{key: row[key] for key in keys}) for row in rows)
    if verification["heldout_runs"] != len(fixed) or not verification["all_completed"]:
        raise ValueError("Archive does not corroborate the held-out run count")
    return {"source_sha256": sources, "office0": [online_metrics(r) for r in office_runs],
            "room0": [online_metrics(r) for r in room_runs], "fixed_gt_mapping": fixed}


def fmt(value, places=3):
    return f"{float(value):.{places}f}" if value is not None and value != "" else "—"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def build_tables():
    replica = read_json(EVIDENCE / "replica_archived_metrics.json")
    history = read_json(EVIDENCE / "october_tum_archive.json")["files"]
    telemetry = read_json(EVIDENCE / "october_tum_telemetry.json")["runs"]
    tum = []
    for key, traces in telemetry.items():
        scene = key.removesuffix("_Opacity_1.0GB")
        base = f"benchmark_results/{key}"
        online = history.get(f"{base}/online_summary.json", {}).get("data", {})
        final = history.get(f"{base}/plot/stats_final.json", {}).get("data", {})
        frontend, backend = traces["frontend"], traces["backend"]
        completed = (frontend["last_event"], backend["last_event"]) == ("frontend_complete", "backend_stop")
        if completed and (online["frames"] != frontend["last_frame_idx"]
                          or online["final_gaussian_count"] != frontend["last_gaussian_count"]
                          or online["parent_cuda_peak_allocated_bytes"] != frontend["peak_allocated_bytes"]):
            raise ValueError(f"Summary and telemetry disagree for {scene}")
        tum.append((scene, f'{online["frames"]:,} completed' if completed
                    else f'last frame index {frontend["last_frame_idx"]} (partial)',
                    fmt(final["rmse"] * 1000, 2) if "rmse" in final else "—",
                    fmt(online.get("online_fps")),
                    fmt(frontend["peak_allocated_bytes"] / MIB, 1), fmt(backend["peak_allocated_bytes"] / MIB, 1),
                    f'{online["final_gaussian_count"]:,}' if completed else "—",
                    f'{max(t["max_gaussian_count"] for t in traces.values()):,}'))
    lines = [
        "# Recovered experimental evidence",
        "",
        "These tables summarize saved runs from the earlier project and Git history. Each row retains the scope of its source experiment.",
        "",
        "## October TUM opacity pilots at nominal 1 GiB",
        "",
        table(("Sequence", "Archived coverage", "ATE RMSE (mm)", "Online FPS",
               "Frontend peak (MiB)", "Backend peak (MiB)", "Final Gaussians", "Max observed Gaussians"), tum),
        "",
        "The complete cases have both completion events and final ATE. The fr3 trace ends without a completion event or archived failure reason. Peaks are PyTorch allocated bytes per process. Rendering metrics were unavailable for these selected cases. The older fr1 density pilot records 15.46 mm ATE and 0.418 FPS on 592 frames.",
        "",
        "[Archived online/ATE summaries](october_tum_archive.json) · [Full-trace summaries and Git blob IDs](october_tum_telemetry.json)",
        "",
        "## Earlier online Replica pilots",
        "",
    ]
    for scene, label in (("office0", "Office 0 slice"), ("room0", "Room 0 prefix")):
        rows = []
        valid = [r for r in replica[scene] if r["rendering_ids"]]
        views = {tuple(json.loads(r["rendering_ids"]) if isinstance(r["rendering_ids"], str)
                       else r["rendering_ids"]) for r in valid}
        if len(views) != 1 or len(valid) != len(replica[scene]):
            raise ValueError(f"Mismatched rendering lists in {scene}")
        for r in replica[scene]:
            if r["completion"] != "completed":
                raise ValueError(f"Incomplete online pilot {scene} {r['policy']}")
            rows.append((r["policy"], r["frames"], fmt(float(r["fixed_ate_rmse"]) * 1000),
                         fmt(r["psnr"], 2), fmt(r["ssim"], 4), fmt(r["lpips"]),
                         fmt(int(r["frames"]) / float(r["runtime_s"])),
                         fmt(float(r["backend_peak_allocated_bytes"]) / MIB, 1),
                         f'{int(r["final_rows"]):,}', r["row_ceiling"] or "—"))
        lines.extend((f"### {label}", "", table(("Policy", "Frames", "Fixed-ID ATE (mm)", "PSNR (dB)", "SSIM",
                                                "LPIPS", "FPS*", "Backend peak allocated (MiB)",
                                                "Final Gaussians", "Row cap"), rows), ""))
    lines.extend((
        "*FPS is calculated as processed frames divided by archived elapsed time. These are single-run comparisons with common rendering views within each scene. The Room 0 learned arms use the earlier Replica LGR models. The active-row cap and backend allocator peak measure different quantities.",
        "",
        "## Earlier Replica repeated fixed-pose diagnostic",
        "",
    ))
    deltas = []
    fixed = replica["fixed_gt_mapping"]
    for scene in ("room1", "office2"):
        by_seed = [{r["arm"]: r for r in fixed if r["scene"] == scene and r["seed"] == seed}
                   for seed in range(3)]
        for field, metric, scale in (("probe_translation_rmse_m", "Probe translation RMSE (mm)", 1000),
                                     ("final_psnr", "Final PSNR (dB)", 1),
                                     ("final_lpips", "Final LPIPS", 1)):
            ds = [scale * (float(r["optimized_lgr"][field]) - float(r["random"][field])) for r in by_seed]
            deltas.append((scene, metric, len(ds), f"{statistics.mean(ds):+.4f}", f"{statistics.stdev(ds):.4f}"))
    lines.extend((
        table(("Scene", "Metric", "Paired seeds", "Mean hybrid − random", "Sample SD of deltas"), deltas),
        "",
        "All 42 archived runs match initialization, schedule, optimizer-step count and peak rows within each scene/seed. Across those runs the peak active count was 38,000 under a 40,000-row cap. The two scenes and three seeds support descriptive consistency checks of this fixed-pose protocol. The registration probes use a fixed map and do not measure end-to-end ATE. The hybrid's rendering results differ by scene.",
        "",
        "[Extracted Replica metrics and source hashes](replica_archived_metrics.json) · [Independent Replica visibility AP rerun](replica_visibility_recheck.json)",
    ))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-results", type=Path, help="Refresh the digest from the earlier local results tree")
    args = parser.parse_args()
    if args.replica_results is not None:
        data = recover_replica(args.replica_results)
        (EVIDENCE / "replica_archived_metrics.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    (EVIDENCE / "RECOVERED_EVIDENCE.md").write_text(build_tables(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
