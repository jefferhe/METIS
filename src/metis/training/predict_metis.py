"""Generate daily METIS scores from a validation-selected checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from metis.data.cache import CachedDailyFeatureBuilder
from metis.data.daily_patch_dataset import DailyPatchBuilder
from metis.data.features import FeatureTransform
from metis.data.normalization import Normalizer
from metis.models.metis import ARCHITECTURE, METIS
from metis.training.score_processing import (
    platform_alignment_enabled,
    platform_score_kwargs,
    platform_score_numpy,
)
from metis.utils.config import ensure_dir
from metis.utils.seed import pick_device


from metis.checkpoints import canonical_config

def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_checkpoint(path: Path) -> dict:
    payload = _torch_load(path)
    required = {"model_state", "config", "normalizer"}
    missing = sorted(required.difference(payload))
    if missing:
        raise KeyError(f"Checkpoint is missing keys: {missing}")
    payload["config"] = canonical_config(payload["config"])
    return payload


def resolve_dates(config: dict, split: str, start: str | None, end: str | None) -> tuple[str, str]:
    if split == "custom":
        if not start or not end:
            raise ValueError("--start and --end are required when --split custom")
        return start, end
    return config["dates"][f"{split}_start"], config["dates"][f"{split}_end"]


def build_builder(config: dict, payload: dict, no_cache: bool, write_cache: bool):
    transform = FeatureTransform(config)
    normalizers = {key: Normalizer.from_json(value) for key, value in payload["normalizer"].items()}
    raw_builder = DailyPatchBuilder(config, transform, normalizers)
    if no_cache or not bool(config.get("cache", {}).get("enabled", False)):
        return raw_builder, transform
    return (
        CachedDailyFeatureBuilder(
            raw_builder,
            config["cache"]["dir"],
            write=write_cache,
            month_workers=int(config.get("cache", {}).get("month_workers", 1)),
            open_day_limit=int(config.get("cache", {}).get("open_day_limit", 16)),
        ),
        transform,
    )


def predict_days(
    model,
    builder,
    days: list[pd.Timestamp],
    device: torch.device,
    include_y: bool,
    config: dict,
) -> pd.DataFrame:
    freq_keys = list(builder.freq_keys)
    if len(freq_keys) != 1:
        raise ValueError(f"METIS prediction expects one frequency key, got {freq_keys}")
    x_name = f"x_{freq_keys[0]}"

    rows = []
    model.eval()
    with torch.no_grad():
        for day in days:
            batch = builder.build_day(day)
            if batch is None:
                continue
            x = torch.from_numpy(batch[x_name]).to(device)
            pred = model(x).detach().float().cpu().numpy().astype(np.float64)
            platform_pred = None
            if platform_alignment_enabled(config):
                platform_pred = platform_score_numpy(
                    pred,
                    batch["score_exposure"],
                    **platform_score_kwargs(config),
                )
            y = batch.get("y")
            for idx, instrument in enumerate(batch["instrument"]):
                row = {
                    "date": str(batch["date"].date()),
                    "target_date": str(batch["target_date"].date()),
                    "instrument": str(instrument),
                    "score": float(pred[idx]),
                    "raw_score": float(pred[idx]),
                }
                if platform_pred is not None:
                    row["platform_score"] = float(platform_pred[idx])
                if include_y and y is not None:
                    row["y"] = float(y[idx])
                rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    grouped = frame.groupby("date")["score"]
    frame["score_rank_pct"] = grouped.rank(method="average", pct=True)
    frame["score_z"] = grouped.transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    if "platform_score" in frame.columns:
        platform_grouped = frame.groupby("date")["platform_score"]
        frame["platform_score_rank_pct"] = platform_grouped.rank(
            method="average",
            pct=True,
        )
    return frame


def predict(checkpoint: Path, output: Path, split: str, start: str | None,
            end: str | None, include_y: bool, no_cache: bool,
            write_cache: bool, device_name: str) -> int:
    payload = load_checkpoint(checkpoint)
    if payload.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Prediction requires a {ARCHITECTURE} checkpoint")
    config = payload["config"]
    start_date, end_date = resolve_dates(config, split, start, end)
    device = pick_device(device_name)
    builder, transform = build_builder(config, payload, no_cache, write_cache)
    model = METIS(config, transform.n_features)
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)
    days = builder.signal_days(start_date, end_date)
    frame = predict_days(model, builder, days, device, include_y, config)
    ensure_dir(output.parent)
    frame.to_csv(output, index=False)
    summary = {"checkpoint": str(checkpoint), "output": str(output),
               "split": split, "start": start_date, "end": end_date,
               "include_y": include_y, "score_rows": len(frame),
               "score_days": int(frame["date"].nunique()) if len(frame) else 0}
    output.with_suffix(output.suffix + ".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "valid", "test", "custom"], default="test")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--no-y", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--write-cache", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    return predict(args.checkpoint, args.output, args.split, args.start, args.end,
                   not args.no_y, args.no_cache, args.write_cache, args.device)


if __name__ == "__main__":
    raise SystemExit(main())

