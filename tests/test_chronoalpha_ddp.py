from __future__ import annotations

import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from bigalpha_fm.models.chronoalpha import ChronoAlphaModel
from bigalpha_fm.training.distributed import (
    DistributedContext,
    all_reduce_counts,
    gather_cross_section,
    gather_cross_section_features,
    shard_cross_section,
    unwrap_model,
    wrap_ddp,
)
from bigalpha_fm.training.pretrain_chronoalpha import ChronoAlphaPretrainTask
from tests.test_chronoalpha import tiny_config


def _load_balance_worker(rank: int, world_size: int, init_file: str):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=f"file://{init_file}",
    )
    context = DistributedContext(rank, world_size, rank, torch.device("cpu"))
    model = ChronoAlphaModel(tiny_config(), n_features=3)
    local_counts = torch.tensor([4.0, 0.0, 0.5, 0.5])
    global_counts = all_reduce_counts(local_counts, context)
    model.update_load_balance(global_counts)
    expected_share = global_counts / global_counts.sum()
    expected_ema = 0.5 * torch.full((4,), 0.25) + 0.5 * expected_share
    expected = torch.tensor([-0.0075, 0.0025, 0.0025, 0.0025])
    torch.testing.assert_close(model.expert_bias, expected)
    torch.testing.assert_close(model.selection_ema, expected_ema)

    gathered = [torch.zeros_like(model.expert_bias) for _ in range(world_size)]
    dist.all_gather(gathered, model.expert_bias)
    for value in gathered[1:]:
        torch.testing.assert_close(value, gathered[0])
    dist.destroy_process_group()


def test_ddp_global_selection_counts_keep_balance_buffers_synchronized():
    if not dist.is_available():
        return
    handle, path = tempfile.mkstemp(prefix="chronoalpha-ddp-")
    os.close(handle)
    os.unlink(path)
    try:
        mp.spawn(_load_balance_worker, args=(2, path), nprocs=2, join=True)
    finally:
        if os.path.exists(path):
            os.unlink(path)


def _training_worker(rank: int, world_size: int, init_file: str):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=f"file://{init_file}",
    )
    context = DistributedContext(rank, world_size, rank, torch.device("cpu"))
    torch.manual_seed(31)
    model = wrap_ddp(ChronoAlphaModel(tiny_config(), n_features=3), context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    torch.manual_seed(100)
    full_x = torch.randn(9, 240, 3)
    full_target_source = torch.randn(9)
    full_exposure_source = torch.stack(
        (full_target_source, torch.arange(9, dtype=torch.float32)),
        dim=1,
    )
    x = shard_cross_section(full_x, context)
    target = shard_cross_section(full_target_source, context)
    exposure = shard_cross_section(full_exposure_source, context)
    assert x.is_contiguous() and target.is_contiguous()
    prediction, routing = model(x, return_routing=True)
    full_prediction, full_target = gather_cross_section(prediction, target, context)
    full_exposure = gather_cross_section_features(exposure, context)
    assert full_prediction.numel() == 9 and full_target.numel() == 9
    assert full_exposure.shape == (9, 2)
    torch.testing.assert_close(full_exposure[:, 0], full_target)
    loss = (full_prediction - full_target).square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()

    bias = unwrap_model(model).expert_bias
    gathered = [torch.zeros_like(bias) for _ in range(world_size)]
    dist.all_gather(gathered, bias)
    for value in gathered[1:]:
        torch.testing.assert_close(value, gathered[0])
    dist.destroy_process_group()


def test_ddp_sparse_forward_differentiable_gather_and_backward():
    if not dist.is_available():
        return
    handle, path = tempfile.mkstemp(prefix="chronoalpha-ddp-train-")
    os.close(handle)
    os.unlink(path)
    try:
        mp.spawn(_training_worker, args=(2, path), nprocs=2, join=True)
    finally:
        if os.path.exists(path):
            os.unlink(path)


def _sparse_pretrain_worker(rank: int, world_size: int, init_file: str):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=f"file://{init_file}",
    )
    context = DistributedContext(rank, world_size, rank, torch.device("cpu"))
    torch.manual_seed(41)
    base = ChronoAlphaModel(tiny_config(), n_features=3)
    task = wrap_ddp(ChronoAlphaPretrainTask(base, mask_ratio=0.25), context)
    optimizer = torch.optim.AdamW(task.parameters(), lr=1e-4)
    x = torch.randn(2, 240, 3)

    for _ in range(2):
        (
            loss,
            clean_logits,
            local_counts,
            patch_counts,
            gate_mass,
            regions,
            token_sum,
            sample_count,
            native_pairs,
            executed_pairs,
            fixed_pairs,
        ) = task(x)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)
        assert clean_logits.shape[-1] == base.n_experts
        assert local_counts.sum() > 0
        assert patch_counts.sum() > 0
        assert token_sum > 0 and sample_count == x.shape[0]
        assert 0 < native_pairs <= executed_pairs <= fixed_pairs
        torch.testing.assert_close(
            gate_mass.sum(), regions
        )

    dist.destroy_process_group()


def test_ddp_sparse_pretraining_runs_consecutive_steps():
    if not dist.is_available():
        return
    handle, path = tempfile.mkstemp(prefix="chronoalpha-ddp-sparse-")
    os.close(handle)
    os.unlink(path)
    try:
        mp.spawn(_sparse_pretrain_worker, args=(2, path), nprocs=2, join=True)
    finally:
        if os.path.exists(path):
            os.unlink(path)
