"""Score one held-out TUM cohort with the frozen student and deployed linear weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from run_experiments import DEFAULT_HEURISTIC_WEIGHTS
from system.common.surrogate_trainer import evaluate_predictions
from system.common.transformer_pruner import load_contextual_snapshots, load_distilled_mlp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/distilled_pruner_mlp.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cohort = load_contextual_snapshots(args.snapshots.resolve(), max_samples_per_snapshot=8000,
                                       min_opacity_filter=0.1, seed=args.seed)
    metadata = cohort.snapshot_metadata
    if not metadata or any(row.get("dataset") != "fr3_office" for row in metadata):
        raise ValueError("Supply only the separately collected fr3_office snapshots")
    model, _ = load_distilled_mlp(args.checkpoint, device="cpu")
    if model.feature_names != cohort.feature_names:
        raise ValueError("Checkpoint and held-out feature order differ")
    with torch.inference_mode():
        features = torch.from_numpy(cohort.X.astype(np.float32))
        learned = torch.cat([model(batch) for batch in features.split(4096)]).numpy()
    heuristics = cohort.X[:, :len(cohort.heuristic_names)]
    linear = heuristics @ np.array([DEFAULT_HEURISTIC_WEIGHTS[key]
                                    for key in cohort.heuristic_names])
    opacity = cohort.X[:, cohort.feature_names.index("opacity")]
    scores = {"opacity": opacity, "uniform": heuristics.mean(axis=1),
              "deployed_linear": linear, "distilled_mlp": learned}
    if not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Non-finite scores")
    result = {
        "scope": "offline Taylor target on original held-out sequence; fixed checkpoint",
        "snapshot_count": len(metadata),
        "row_count": len(cohort.y),
        "sampling_seed": args.seed,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "snapshots": [
            {"file": str(Path(row["snapshot_file"]).relative_to(args.snapshots.resolve())),
             "frame_idx": row.get("frame_idx"), "rows": row["num_samples_used"]}
            for row in metadata
        ],
        "metrics": {name: evaluate_predictions(cohort.y, values, cohort.groups)
                    for name, values in scores.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
