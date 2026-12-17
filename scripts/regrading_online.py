"""Run paired MonoGS trials and aggregate run-level uncertainty."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_METRICS = ("ate_rmse_m", "psnr", "ssim", "lpips", "peak_vram_mb", "fps",
               "final_gaussians", "final_map_bits", "wall_time_s")
METRICS = (*CSV_METRICS, "online_runtime_s", "threshold_ranker_prune_events",
           "threshold_ranker_prune_p95_ms")
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}


def summary(values):
    if not values:
        return {"n": 0, "mean": None, "sample_sd": None, "t95_ci": None}
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else None
    critical = T95.get(len(values))
    half = critical * sd / math.sqrt(len(values)) if critical is not None else None
    return {"n": len(values), "mean": mean, "sample_sd": sd,
            "t95_ci": [mean - half, mean + half] if half is not None else None}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def collect(root, seeds, scenes, modes, budgets):
    records = {}
    for seed in seeds:
        csv_path = root / f"seed_{seed}" / "benchmark_results.csv"
        if not csv_path.is_file():
            continue
        with csv_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = (seed, row["dataset"], row["memory_mode"], float(row["vram_limit_gb"]))
                if key in records:
                    raise ValueError(f"Duplicate run: {key}")
                records[key] = row

    def trial(seed, scene, mode, budget):
        row = records.get((seed, scene, mode, budget), {})
        status = row.get("status", "missing")
        metrics = dict.fromkeys(METRICS)
        views = None
        if status == "Success":
            directory = root / f"seed_{seed}" / f"MonoGS_{scene}_{mode}_{budget}GB"
            try:
                if (directory / "OOM_CRASH.flag").exists() or (
                    read_json(directory / "run_status.json")["status"] != "completed"
                ):
                    raise ValueError("worker did not record successful completion")
                online = read_json(directory / "online_summary.json")
                trajectory = read_json(directory / "plot" / "trj_fixed_final.json")
                rendering = read_json(directory / "psnr" / "before_opt" / "final_result.json")
                frames = online["frames"]
                views = (tuple(trajectory["trj_id"]), tuple(rendering["view_ids"]))
                if (frames < 3 or frames != online["expected_frames"]
                    or views != (tuple(range(frames)), tuple(range(0, frames, 5)))):
                    raise ValueError("incomplete or mismatched fixed evaluation IDs")
                metrics = {name: float(row[name]) for name in CSV_METRICS}
                metrics["online_runtime_s"] = float(online["online_runtime_s"])
                if not all(math.isfinite(value) for value in metrics.values()):
                    raise ValueError("non-finite metrics")
                backend = list(directory.glob("telemetry_backend_*.csv"))
                if len(backend) != 1:
                    raise ValueError("expected exactly one backend telemetry file")
                with backend[0].open(newline="", encoding="utf-8") as stream:
                    durations = sorted(float(event["policy_wall_ms"]) for event in csv.DictReader(stream)
                                       if event["event"] == "custom_memory_prune")
                if not all(math.isfinite(value) and value >= 0 for value in durations):
                    raise ValueError("invalid pruning duration")
                metrics["threshold_ranker_prune_events"] = len(durations)
                metrics["threshold_ranker_prune_p95_ms"] = (
                    durations[math.ceil(0.95 * len(durations)) - 1] if durations else None
                )
            except (OSError, ValueError, KeyError) as error:
                status = f"Invalid evidence: {error}"
                metrics = dict.fromkeys(METRICS)
        return {"seed": seed, "status": status, "metrics": metrics, "views": views}

    out = []
    for scene in scenes:
        for budget in budgets:
            arms = {mode: [trial(seed, scene, mode, budget) for seed in seeds] for mode in modes}
            distinct_views = {run["views"] for runs in arms.values() for run in runs
                              if run["status"] == "Success"}
            record = {
                "scene": scene, "budget_gib": budget,
                "fixed_ids_match_across_completed_runs": len(distinct_views) == 1,
                "arms": {mode: {
                    "trials": [{k: v for k, v in run.items() if k != "views"} for run in runs],
                    "metrics": {metric: summary([r["metrics"][metric] for r in runs
                                                  if r["status"] == "Success" and r["metrics"][metric] is not None])
                                for metric in METRICS},
                } for mode, runs in arms.items()},
            }
            if "custom" in arms and "mlp" in arms:
                pairs = [(linear, learned) for linear, learned in zip(arms["custom"], arms["mlp"])
                         if linear["status"] == learned["status"] == "Success"
                         and linear["views"] == learned["views"] and len(distinct_views) == 1]
                record["mlp_minus_linear"] = {
                    "seeds": [linear["seed"] for linear, _ in pairs],
                    "metrics": {metric: summary([learned["metrics"][metric] - linear["metrics"][metric]
                                                  for linear, learned in pairs
                                                  if linear["metrics"][metric] is not None
                                                  and learned["metrics"][metric] is not None])
                                for metric in METRICS},
                }
            out.append(record)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", choices=("fr1_desk", "fr2_xyz", "fr3_office"),
                        default=["fr1_desk", "fr3_office"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.5])
    parser.add_argument("--modes", nargs="+", choices=("upstream", "reference", "infrastructure", "custom", "mlp"),
                        default=["custom", "mlp"])
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--map-limit-mib", type=float)
    parser.add_argument("--cpu-transfer", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if any(len(set(items)) != len(items) for items in (args.seeds, args.scenes, args.budgets, args.modes)):
        parser.error("Seeds, scenes, budgets and modes must be unique")
    if any(x < 0 or x > 2**32 - 1 for x in args.seeds):
        parser.error("Seeds must be unsigned 32-bit integers")
    if any(not math.isfinite(x) or x <= 0 for x in args.budgets):
        parser.error("Budgets must be positive and finite")
    if args.max_frames is not None and args.max_frames < 3:
        parser.error("A capped trial needs at least three frames")
    if args.map_limit_mib is not None and (
        not math.isfinite(args.map_limit_mib) or args.map_limit_mib <= 0
    ):
        parser.error("Map cap must be positive and finite")
    output = args.output.resolve()
    if args.summarize:
        plan = read_json(output / "plan.json")
        write_json(output / "paired_summary.json", collect(
            output, plan["seeds"], plan["scenes"], plan["modes"], plan["budgets_gib"]))
        return

    commands = []
    for seed in args.seeds:
        command = [
            sys.executable, str(ROOT / "run_experiments.py"), "--system", "MonoGS",
            "--dataset", ",".join(args.scenes), "--pruning-modes", ",".join(args.modes),
            "--vram-limits-gb", ",".join(map(str, args.budgets)), "--seed", str(seed),
            "--python-exe", sys.executable, "--single-thread", "--fixed-eval", "--no-video",
            "--output-dir", str(output), "--run-name", f"seed_{seed}",
        ]
        if args.max_frames is not None:
            command.extend(["--max-frames", str(args.max_frames)])
        if args.map_limit_mib is not None:
            command.extend(["--map-limit-mb", str(args.map_limit_mib)])
        if args.cpu_transfer:
            command.append("--cpu-transfer")
        commands.append(command)
    sizes = (len(args.scenes), len(args.budgets), len(args.modes), len(args.seeds))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    checkpoint = ROOT / "models" / "distilled_pruner_mlp.pt"
    tracked_changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True
    ).splitlines()
    plan = {"revision": revision, "tracked_worktree_changes": tracked_changes,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "scenes": args.scenes, "budgets_gib": args.budgets, "seeds": args.seeds,
            "modes": args.modes, "max_frames": args.max_frames,
            "map_limit_mib": args.map_limit_mib, "cpu_transfer": args.cpu_transfer,
            "online_trials": math.prod(sizes), "commands": commands}
    print(json.dumps(plan, indent=2))
    if not args.execute:
        return
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    results = {}
    for seed, command in zip(args.seeds, commands):
        with (output / f"seed_{seed}.log").open("w", encoding="utf-8") as log:
            results[str(seed)] = subprocess.run(command, cwd=ROOT, stdout=log,
                                                stderr=subprocess.STDOUT, check=False).returncode
        write_json(output / "runner_exit_codes.json", results)
    records = collect(output, args.seeds, args.scenes, args.modes, args.budgets)
    write_json(output / "paired_summary.json", records)
    if any(run["status"] != "Success" for record in records for arm in record["arms"].values()
           for run in arm["trials"]):
        raise SystemExit("Some trials did not complete with valid metrics. See paired_summary.json.")


if __name__ == "__main__":
    main()
