"""Build the versioned ChronoAlpha daily feature cache before launching DDP."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from bigalpha_fm.data.builder_cache import maybe_enable_cache
from bigalpha_fm.data.daily_patch_dataset import DailyPatchBuilder
from bigalpha_fm.data.features import FeatureTransform
from bigalpha_fm.training.pretrain_chronoalpha import (
    configure_torch_runtime,
    load_or_fit_normalizers,
)
from bigalpha_fm.utils.config import ensure_dir, load_config
from bigalpha_fm.utils.seed import set_seed


def build_cache(config: dict, splits: list[str]) -> int:
    configure_torch_runtime(config)
    set_seed(int(config["training"]["seed"]))
    output_dir = Path(config["output_dir"])
    ensure_dir(output_dir)
    transform = FeatureTransform(config)
    normalizers = load_or_fit_normalizers(config, transform, output_dir)
    raw_builder = DailyPatchBuilder(config, transform, normalizers)

    split_days = {}
    for split in splits:
        split_days[split] = raw_builder.signal_days(
            config["dates"][f"{split}_start"],
            config["dates"][f"{split}_end"],
        )
    local_config = copy.deepcopy(config)
    local_config.setdefault("cache", {})["enabled"] = True
    local_config["cache"]["prebuild"] = True
    local_config["cache"]["write"] = True
    maybe_enable_cache(local_config, raw_builder, output_dir, split_days)
    print(
        f"daily feature cache ready: splits={','.join(splits)} "
        f"dir={local_config['cache']['dir']}",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "valid", "test"],
        default=["train", "valid", "test"],
    )
    args = parser.parse_args()
    return build_cache(load_config(args.config), args.splits)


if __name__ == "__main__":
    raise SystemExit(main())
