from __future__ import annotations

import numpy as np
import torch


DEFAULT_STYLE_EXPOSURE_COLS = (
    "SIZE",
    "BETA",
    "MOMENTUM",
    "RESVOL",
    "LIQUIDTY",
    "BTOP",
    "EARNYILD",
    "GROWTH",
    "LEVERAGE",
    "SIZENL",
)


def platform_alignment_enabled(config: dict) -> bool:
    return bool(config.get("platform_alignment", {}).get("enabled", False))


def style_exposure_cols(config: dict) -> tuple[str, ...]:
    values = config.get("platform_alignment", {}).get(
        "exposure_cols",
        DEFAULT_STYLE_EXPOSURE_COLS,
    )
    cols = tuple(str(value) for value in values)
    if not cols:
        raise ValueError("platform_alignment.exposure_cols cannot be empty")
    return cols


def platform_score_torch(
    score: torch.Tensor,
    exposure: torch.Tensor,
    *,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
    ridge: float = 1e-6,
    min_obs: int = 50,
) -> torch.Tensor:
    """Apply cross-sectional score preprocessing.

    The returned residual remains differentiable with respect to ``score``.
    Exposure values and winsorization bounds are treated as fixed controls.
    """

    if score.ndim != 1:
        raise ValueError(f"score must be 1D, got {tuple(score.shape)}")
    if exposure.ndim != 2 or exposure.shape[0] != score.numel():
        raise ValueError(
            "exposure must have shape [N, R] aligned with score; "
            f"got score={tuple(score.shape)} exposure={tuple(exposure.shape)}"
        )
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("winsorization quantiles must satisfy 0 <= lower < upper <= 1")
    if ridge < 0.0:
        raise ValueError("ridge must be non-negative")

    work_score = score.float()
    work_exposure = exposure.detach().to(device=score.device, dtype=torch.float32)
    if not bool(torch.isfinite(work_score).all()):
        raise ValueError("score contains non-finite values")
    if not bool(torch.isfinite(work_exposure).all()):
        raise ValueError("exposure contains non-finite values")

    bounds = torch.quantile(
        work_score.detach(),
        torch.tensor(
            [lower_quantile, upper_quantile],
            device=work_score.device,
            dtype=work_score.dtype,
        ),
    )
    clipped = work_score.clamp(min=bounds[0], max=bounds[1])
    standardized = (
        clipped - clipped.mean()
    ) / clipped.std(unbiased=False).clamp_min(1e-6)

    required = max(int(min_obs), int(work_exposure.shape[1]) + 2)
    if score.numel() < required:
        return standardized

    exposure_std = work_exposure.std(dim=0, unbiased=False)
    active = exposure_std > 1e-8
    if not bool(active.any()):
        return standardized
    controls = work_exposure[:, active]
    controls = (
        controls - controls.mean(dim=0, keepdim=True)
    ) / controls.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    design = torch.cat(
        (
            torch.ones(
                (controls.shape[0], 1),
                device=controls.device,
                dtype=controls.dtype,
            ),
            controls,
        ),
        dim=1,
    )
    regularizer = torch.eye(
        design.shape[1],
        device=design.device,
        dtype=design.dtype,
    ) * float(ridge)
    regularizer[0, 0] = 0.0
    beta = torch.linalg.solve(
        design.transpose(0, 1) @ design + regularizer,
        design.transpose(0, 1) @ standardized,
    )
    return standardized - design @ beta


def platform_score_numpy(
    score: np.ndarray,
    exposure: np.ndarray,
    **kwargs,
) -> np.ndarray:
    with torch.no_grad():
        residual = platform_score_torch(
            torch.as_tensor(np.asarray(score), dtype=torch.float32),
            torch.as_tensor(np.asarray(exposure), dtype=torch.float32),
            **kwargs,
        )
    return residual.cpu().numpy().astype(np.float64, copy=False)


def platform_score_kwargs(config: dict) -> dict[str, float | int]:
    cfg = config.get("platform_alignment", {})
    quantiles = cfg.get("score_winsor_quantiles", [0.01, 0.99])
    if len(quantiles) != 2:
        raise ValueError("score_winsor_quantiles must contain [lower, upper]")
    return {
        "lower_quantile": float(quantiles[0]),
        "upper_quantile": float(quantiles[1]),
        "ridge": float(cfg.get("ridge", 1e-6)),
        "min_obs": int(cfg.get("min_obs", 50)),
    }


__all__ = [
    "DEFAULT_STYLE_EXPOSURE_COLS",
    "platform_alignment_enabled",
    "platform_score_kwargs",
    "platform_score_numpy",
    "platform_score_torch",
    "style_exposure_cols",
]
