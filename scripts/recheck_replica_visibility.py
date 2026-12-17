"""Recheck the older Replica visibility experiment from frozen, hash-pinned local artifacts."""
import argparse
from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path
import pickle
import statistics
import zipfile

import numpy as np

ARCHIVE_SHA = "674c2c11fbe989d12a480505c01f043cb486deb0ddb02372034e7e97bbac400d"
CHECKPOINT_SHA = "7d2988c03ccbd77b5c13688dd95c571ca6af4c618dc91770dbf013838a550d32"


class FloatTensorMetadata(pickle.Unpickler):
    """Decode only inert descriptions of float tensor storage from the known checkpoint."""
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch", "FloatStorage"):
            return "FloatStorage"
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, shape, stride, *_: (storage, offset, shape, stride)
        raise ValueError(f"Unexpected pickle reference: {module}.{name}")

    def persistent_load(self, key):
        if key[0] != "storage" or key[1] != "FloatStorage" or not key[2].isdigit():
            raise ValueError("Unexpected storage descriptor")
        return key


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_state(checkpoint):
    if sha(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("Expected the pinned Replica LGR checkpoint")
    with zipfile.ZipFile(checkpoint) as archive:
        info = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
        root = info.removesuffix("data.pkl")
        payload = FloatTensorMetadata(io.BytesIO(archive.read(info))).load()
        state = {}
        for name, (storage, offset, shape, stride) in payload["state_dict"].items():
            raw = np.frombuffer(archive.read(root + "data/" + storage[2]), dtype="<f4")
            if len(raw) != storage[-1] or offset or tuple(stride) != tuple(
                np.empty(shape, dtype=np.float32).strides[i] // 4 for i in range(len(shape))
            ):
                raise ValueError("Unexpected checkpoint tensor layout")
            state[name] = raw.reshape(shape)
    return state


def average_precision(labels, values):
    order = np.argsort(-values, kind="stable")
    scores = values[order]
    end = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    hits = np.cumsum(labels[order])[end]
    return float(np.dot(np.diff(np.r_[0., hits / labels.sum()]), hits / (end + 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Earlier MonoGS results directory")
    args = parser.parse_args()
    root = args.results
    archive = root / "lgr_initial/test/samples.npz"
    checkpoint = root / "lgr_initial/no_neighborhood/best.pt"
    state = load_state(checkpoint)
    archive_sha = sha(archive)
    if archive_sha != ARCHIVE_SHA:
        raise ValueError("Expected the pinned Replica row archive")
    with np.load(archive, allow_pickle=False) as data:
        x, y, frame = data["features"][:, :7], data["targets"], data["frame"]
    scores = []
    for start in range(0, len(x), 8192):
        batch = (x[start:start + 8192] - state["mean"]) / state["std"]
        for index in (0, 2, 4):
            batch = batch @ state[f"layers.{index}.weight"].T + state[f"layers.{index}.bias"]
            if index != 4:
                np.maximum(batch, 0, out=batch)
        scores.append(batch.ravel())
    scores = np.concatenate(scores)
    baseline = np.where(x[:, 6] == 0, -x[:, 5], -np.inf)
    per_state = []
    for frame_id in np.unique(frame):
        mask = frame == frame_id
        if not 0 < y[mask].sum() < mask.sum():
            raise ValueError("State does not contain both labels")
        a, b = (average_precision(y[mask], value[mask]) for value in (scores, baseline))
        per_state.append({"frame": int(frame_id), "rows": int(mask.sum()), "lgr_ap": a,
                          "recency_ap": b, "delta_ap": a - b})
    out = {"scope": "historical Replica LGR visibility labels (independent NumPy inference)",
           "archive_sha256": archive_sha, "checkpoint_sha256": CHECKPOINT_SHA,
           "rows": len(y), "prevalence": float(y.mean()), "lgr_pooled_ap": average_precision(y, scores),
           "recency_pooled_ap": average_precision(y, baseline), "states": per_state,
           "mean_state_delta_ap": statistics.mean(r["delta_ap"] for r in per_state),
           "sample_sd_state_delta_ap": statistics.stdev(r["delta_ap"] for r in per_state),
           "lgr_wins": sum(r["delta_ap"] > 0 for r in per_state)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
