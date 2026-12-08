"""Normalize archived state-dict checkpoint metadata for the METIS API."""
from __future__ import annotations
from copy import deepcopy


def canonical_config(config: dict) -> dict:
    config = deepcopy(config)
    if "metis" in config:
        return config
    candidates = [key for key, value in config.items()
                  if isinstance(value, dict) and
                  {"patch_lens", "top_k", "routing_region_len"}.issubset(value)]
    if len(candidates) != 1:
        raise ValueError("Checkpoint must contain one unambiguous METIS routing configuration")
    config["metis"] = config.pop(candidates[0])
    return config
