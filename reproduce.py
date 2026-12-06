"""Regenerate all seven Table 1 curves on CPU from the approved mirror."""

import argparse
from pathlib import Path
import subprocess
import sys

from huggingface_hub import snapshot_download

from benchmark.assets import CLIP_MODEL, REVE_MODEL, REVE_POSITIONS
from benchmark.stage import stage
from model.regenerate import STAGES

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "clip": ("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "1a25a446712ba5ee05982a381eed697ef9b435cf", CLIP_MODEL),
    "reve": ("brain-bzh/reve-base", "33841986f6cc1438d9dcdbca5a2137d60f6007d9", REVE_MODEL),
    "positions": ("brain-bzh/reve-positions", "befa5b57a455b77cf302daf610c2e9ed8140bace", REVE_POSITIONS),
    "timestral": ("mistralai/Timestral-28M", "49b26409ac87b5935539a5d8ffe7f397b720db47",
                  ("config.json", "model.safetensors")),
    "eegpt": ("braindecode/eegpt-pretrained", "219dd7b2d1e294007ea88b0a4dfec73b90bd2b6e",
              ("model.safetensors",)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Private working directory outside the checkout")
    parser.add_argument("--data", type=Path, help="Existing read-only four-panel input from benchmark.stage")
    parser.add_argument("--out", type=Path, required=True, help="Destination for aggregate calibration.json")
    args = parser.parse_args()
    work = args.work.resolve()
    out = args.out.resolve()
    data = args.data.resolve() if args.data else work / "official-habs"
    if work.is_relative_to(ROOT) or ROOT.is_relative_to(work):
        parser.error("Choose a private working directory separate from the checkout.")
    if out.is_relative_to(data) or work.is_relative_to(data):
        parser.error("Keep working files and outputs outside the input dataset.")
    work.mkdir(parents=True, exist_ok=True)
    if args.data is None:
        stage(data)
    assets = work / "assets"
    for folder, (model, revision, files) in ASSETS.items():
        snapshot_download(model, revision=revision, allow_patterns=list(files), local_dir=assets / folder)
    for name in STAGES:
        subprocess.run([sys.executable, ROOT / "model/regenerate.py", name, "--data-dir", data,
                        "--work-dir", work / "build", "--assets-dir", assets, "--resume"], check=True)
    replay = work / "build/replay"
    subprocess.run([sys.executable, "-m", "benchmark.prepare", "--data", data, "--out", out,
                    "--clip-model", assets / "clip", "--reve", replay / "reve.npz",
                    "--generated-replay-dir", replay], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
