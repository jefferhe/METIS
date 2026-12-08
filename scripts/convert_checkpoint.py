"""Write an archived state-dict checkpoint using the current METIS configuration schema."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from metis.checkpoints import canonical_config
from metis.models import ARCHITECTURE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new checkpoint path")
    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    if payload.get("architecture") != ARCHITECTURE:
        raise ValueError("Checkpoint architecture does not match METIS")
    payload["config"] = canonical_config(payload["config"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)


if __name__ == "__main__":
    main()
