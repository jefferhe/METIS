from __future__ import annotations

from bigalpha_fm.data.cache import CachedDailyFeatureBuilder


def maybe_enable_cache(config: dict, raw_builder, output_dir, split_days: dict):
    cache_cfg = config.get("cache", {})
    if not bool(cache_cfg.get("enabled", False)):
        return raw_builder

    mode = str(cache_cfg.get("mode", "daily_features"))
    if mode != "daily_features":
        raise ValueError(f"Unsupported cache mode {mode!r}")
    cache_dir = cache_cfg.get("dir", output_dir / "cache")
    builder = CachedDailyFeatureBuilder(
        raw_builder,
        cache_dir,
        write=bool(cache_cfg.get("write", True)),
        month_workers=int(cache_cfg.get("month_workers", 1)),
        open_day_limit=int(cache_cfg.get("open_day_limit", 16)),
    )
    print(f"cache_dir={cache_dir} mode={mode}", flush=True)
    if bool(cache_cfg.get("prebuild", True)):
        builder.prebuild(split_days)
    return builder


__all__ = ["maybe_enable_cache"]
