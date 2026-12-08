from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather as differentiable_all_gather
from torch.nn.parallel import DistributedDataParallel


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def initialize_distributed(config: dict) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        timeout_minutes = int(
            config.get("training", {}).get("distributed_timeout_minutes", 1440)
        )
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                timeout=timedelta(minutes=timeout_minutes),
            )
        return DistributedContext(rank, world_size, local_rank, device)

    requested = config.get("training", {}).get("device", "auto")
    if torch.cuda.is_available() and requested != "cpu":
        if isinstance(requested, str) and requested.startswith("cuda:"):
            device = torch.device(requested)
        else:
            device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    return DistributedContext(0, 1, device.index or 0, device)


def wrap_ddp(model: torch.nn.Module, context: DistributedContext) -> torch.nn.Module:
    if not context.enabled:
        return model
    device_ids = [context.local_rank] if context.device.type == "cuda" else None
    return DistributedDataParallel(
        model,
        device_ids=device_ids,
        output_device=context.local_rank if device_ids else None,
        broadcast_buffers=False,
        find_unused_parameters=True,
    )


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def barrier(context: DistributedContext) -> None:
    if context.enabled:
        if context.device.type == "cuda":
            dist.barrier(device_ids=[context.local_rank])
        else:
            dist.barrier()


def cleanup_distributed(context: DistributedContext) -> None:
    if context.enabled and dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_counts(counts: torch.Tensor, context: DistributedContext) -> torch.Tensor:
    counts = counts.detach().clone()
    if context.enabled:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    return counts


def shard_cross_section(x: torch.Tensor, context: DistributedContext) -> torch.Tensor:
    if not context.enabled:
        return x
    return x[context.rank :: context.world_size].contiguous()


def gather_cross_section(
    prediction: torch.Tensor,
    target: torch.Tensor,
    context: DistributedContext,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not context.enabled:
        return prediction, target

    local_size = torch.tensor([prediction.numel()], device=prediction.device, dtype=torch.long)
    sizes = [torch.zeros_like(local_size) for _ in range(context.world_size)]
    dist.all_gather(sizes, local_size)
    lengths = [int(value.item()) for value in sizes]
    max_size = max(lengths)
    if max_size == 0:
        raise RuntimeError("Every DDP rank received an empty cross-section")

    pred_padded = F_pad_1d(prediction, max_size).contiguous()
    target_padded = F_pad_1d(target, max_size).contiguous()
    gathered_pred = differentiable_all_gather(pred_padded)
    gathered_target = [torch.zeros_like(target_padded) for _ in range(context.world_size)]
    dist.all_gather(gathered_target, target_padded)
    full_prediction = torch.cat(
        [value[:length] for value, length in zip(gathered_pred, lengths)],
        dim=0,
    )
    full_target = torch.cat(
        [value[:length] for value, length in zip(gathered_target, lengths)],
        dim=0,
    )
    return full_prediction, full_target


def gather_cross_section_features(
    features: torch.Tensor,
    context: DistributedContext,
) -> torch.Tensor:
    """Gather a non-trainable [N, ...] tensor in the same order as predictions."""
    if not context.enabled:
        return features
    if features.ndim < 1:
        raise ValueError("features must have a leading cross-sectional dimension")

    local_size = torch.tensor(
        [features.shape[0]],
        device=features.device,
        dtype=torch.long,
    )
    sizes = [torch.zeros_like(local_size) for _ in range(context.world_size)]
    dist.all_gather(sizes, local_size)
    lengths = [int(value.item()) for value in sizes]
    max_size = max(lengths)
    if max_size == 0:
        raise RuntimeError("Every DDP rank received an empty cross-section")

    if features.shape[0] < max_size:
        padding = features.new_zeros((max_size - features.shape[0], *features.shape[1:]))
        features = torch.cat((features, padding), dim=0)
    gathered = [torch.zeros_like(features) for _ in range(context.world_size)]
    dist.all_gather(gathered, features.contiguous())
    return torch.cat(
        [value[:length] for value, length in zip(gathered, lengths)],
        dim=0,
    )


def F_pad_1d(value: torch.Tensor, size: int) -> torch.Tensor:
    if value.ndim != 1:
        raise ValueError(f"Expected a 1D tensor, got {tuple(value.shape)}")
    if value.numel() == size:
        return value
    return torch.cat([value, value.new_zeros(size - value.numel())], dim=0)


__all__ = [
    "DistributedContext",
    "all_reduce_counts",
    "barrier",
    "cleanup_distributed",
    "gather_cross_section",
    "gather_cross_section_features",
    "initialize_distributed",
    "shard_cross_section",
    "unwrap_model",
    "wrap_ddp",
]
