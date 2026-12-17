"""Check the restored MonoGS configurations and reference files without CUDA."""
import hashlib
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MONOGS = ROOT / "system" / "MonoGS"
EXPECTED_STUDENT = "0640cde469bb725c9d5f339f09800a2923cb0734da860266700a8b18fe7b5247"


def main():
    spec = importlib.util.spec_from_file_location("config_utils", MONOGS / "utils" / "config_utils.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)

    previous = Path.cwd()
    try:
        os.chdir(MONOGS)
        configs = sorted(Path("configs").rglob("*.yaml"))
        if not configs:
            raise ValueError("No MonoGS configuration files found")
        for config in configs:
            settings = loader.load_config(config)
            if not settings.get("Dataset"):
                raise ValueError(f"Missing Dataset configuration in {config}")
        tum = Path("configs/rgbd/tum")
        for sequence in ("fr1_desk", "fr2_xyz", "fr3_office"):
            settings = loader.load_config(tum / f"{sequence}.yaml")
            if (settings["Dataset"]["type"] != "tum"
                    or settings["Dataset"]["Calibration"]["depth_scale"] != 5000
                    or settings["Training"]["mapping_itr_num"] != 150
                    or settings["Training"]["gaussian_th"] != 0.7):
                raise ValueError(f"Unexpected restored TUM defaults for {sequence}")
    finally:
        os.chdir(previous)
    for rel in ("submodules/simple-knn/setup.py", "submodules/diff-gaussian-rasterization/setup.py"):
        if not (MONOGS / rel).is_file():
            raise FileNotFoundError(MONOGS / rel)
    checkpoint = ROOT / "models" / "distilled_pruner_mlp.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != EXPECTED_STUDENT:
        raise ValueError("Submission checkpoint SHA-256 mismatch")
    print(f"Loaded {len(configs)} MonoGS YAML files. TUM defaults and submission checkpoint match.")


if __name__ == "__main__":
    main()
