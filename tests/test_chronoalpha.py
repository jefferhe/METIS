from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from bigalpha_fm.models.chronoalpha import ARCHITECTURE, ChronoAlphaModel
from bigalpha_fm.training.losses import (
    ChronoAlphaRankingLoss,
    SpearmanAlignedLoss,
    spearman_aligned_loss,
    stratified_pairwise_rank_loss,
)


def tiny_config() -> dict:
    return {
        "frequency": {
            "bar1m": {
                "lookback_days": 2,
                "bars_per_day": 120,
                "seq_len": 240,
                "session_lengths": [120],
            }
        },
        "chronoalpha": {
            "router_atom_len": 5,
            "routing_region_len": 60,
            "patch_lens": [5, 15, 30, 60],
            "n_routed_experts": 4,
            "expert_hidden": 32,
            "top_k": 2,
            "routing_temperature": 1.0,
            "attention_bucket_size": 2,
            "balance_mode": "count_bias",
            "aux_balance_weight": 0.01,
            "bias_update_speed": 0.01,
            "selection_ema_decay": 0.5,
            "bias_clip": 0.20,
            "minimum_selection_share": 0.10,
            "maximum_selection_share": 0.45,
            "dense_warmup_epochs": 0,
            "expert_prior": [0.25] * 4,
            "mask_span_lens": [5, 15, 30, 60],
        },
        "model": {
            "name": "Metis",
            "d_model": 32,
            "nhead": 4,
            "nlayers": 1,
            "dim_ff": 64,
            "dropout": 0.0,
        },
        "training": {
            "head_lr": 1e-3,
            "router_lr": 5e-4,
            "experts_lr": 2e-4,
            "backbone_lr": 2e-4,
        },
    }


def build_model() -> ChronoAlphaModel:
    torch.manual_seed(13)
    return ChronoAlphaModel(tiny_config(), n_features=3)


def test_joint_multivariate_resolution_shapes():
    model = build_model().eval()
    x = torch.randn(4, 240, 3)
    base = model.base_patchify(x)
    sessions = model.sessionize(x)
    regions = model.regionize(x)
    prediction, routing = model(x, return_routing=True)

    assert base.shape == (4, 2, 24, 5, 3)
    assert sessions.shape == (4, 2, 120, 3)
    assert regions.shape == (4, 4, 60, 3)
    for patch_len in model.patch_lens:
        patches = model.resolution_patchify(x, patch_len)
        assert patches.shape == (4, 4, 60 // patch_len, patch_len, 3)
    assert prediction.shape == (4,)
    assert routing.clean_logits.shape == (4, 4, 4)
    assert routing.clean_probabilities.shape == (4, 4, 4)
    assert routing.calibrated_logits.shape == (4, 4, 4)
    assert routing.routing_probabilities.shape == (4, 4, 4)
    assert routing.selected.shape == (4, 4, 4)
    assert routing.fusion_weights.shape == (4, 4, 4)
    assert routing.patch_starts.shape == routing.valid_tokens.shape
    assert routing.patch_starts.shape[1] == int(routing.token_counts.max())
    torch.testing.assert_close(routing.fusion_weights.sum(dim=-1), torch.ones(4, 4))
    torch.testing.assert_close(routing.local_gate_mass.sum(), torch.tensor(16.0))


def test_granularity_ablation_accepts_single_and_restricted_candidate_sets():
    for patch_lens, top_k in [([15], 1), ([5, 15, 30], 2)]:
        config = tiny_config()
        chrono = config["chronoalpha"]
        chrono["patch_lens"] = patch_lens
        chrono["n_routed_experts"] = len(patch_lens)
        chrono["top_k"] = top_k
        chrono["expert_prior"] = [1.0 / len(patch_lens)] * len(patch_lens)
        if len(patch_lens) == 1:
            chrono["minimum_selection_share"] = 0.0
            chrono["maximum_selection_share"] = 1.0

        model = ChronoAlphaModel(config, n_features=3).eval()
        prediction, routing = model(torch.randn(2, 240, 3), return_routing=True)

        assert model.patch_lens == tuple(patch_lens)
        assert prediction.shape == (2,)
        assert routing.selected.shape[-1] == len(patch_lens)
        assert torch.all(routing.selected.sum(dim=-1) == top_k)
        torch.testing.assert_close(
            routing.fusion_weights.sum(dim=-1),
            torch.ones_like(routing.fusion_weights[..., 0]),
        )


def test_every_resolution_stays_inside_day_and_session_boundaries():
    model = build_model()
    timeline = torch.arange(240, dtype=torch.float32).view(1, 240, 1).expand(-1, -1, 3)
    for patch_len in model.patch_lens:
        patches = model.resolution_patchify(timeline, patch_len)
        assert patches.shape[2] * patch_len == 60
        first_region_last = patches[0, 0, -1, :, 0]
        second_region_first = patches[0, 1, 0, :, 0]
        second_day_first = patches[0, 2, 0, :, 0]
        torch.testing.assert_close(
            first_region_last,
            torch.arange(60 - patch_len, 60, dtype=torch.float32),
        )
        torch.testing.assert_close(
            second_region_first,
            torch.arange(60, 60 + patch_len, dtype=torch.float32),
        )
        torch.testing.assert_close(
            second_day_first,
            torch.arange(120, 120 + patch_len, dtype=torch.float32),
        )
        assert float(first_region_last.max()) < float(second_region_first.min())
        assert float(second_region_first.max()) < float(second_day_first.min())


def test_top2_selection_uses_bias_but_refusion_uses_clean_affinity():
    model = build_model().train()
    clean_logits = torch.tensor([2.0, 1.0, 0.0, -1.0]).view(1, 1, -1)
    model.expert_bias.copy_(torch.tensor([-2.0, -2.0, 2.0, 2.0]))
    (
        clean_probabilities,
        calibrated_logits,
        routing_probabilities,
        selected,
        weights,
        counts,
        gate_mass,
    ) = model._route(clean_logits)

    assert selected.tolist() == [[[False, False, True, True]]]
    expected_clean = torch.sigmoid(clean_logits)
    expected_calibrated = expected_clean + model.expert_bias.view(1, 1, -1)
    torch.testing.assert_close(clean_probabilities, expected_clean)
    torch.testing.assert_close(calibrated_logits, expected_calibrated)
    torch.testing.assert_close(
        routing_probabilities,
        torch.softmax(expected_calibrated, dim=-1),
    )
    expected = torch.zeros(4)
    expected[2:] = expected_clean.flatten()[2:] / expected_clean.flatten()[2:].sum()
    torch.testing.assert_close(weights, expected.view(1, 1, -1))
    torch.testing.assert_close(counts, selected.sum(dim=(0, 1)).float())
    torch.testing.assert_close(gate_mass, weights.sum(dim=(0, 1)))


def test_top2_cardinality_is_fixed():
    model = build_model().train()
    confident = torch.logit(torch.tensor([0.85, 0.08, 0.04, 0.03])).view(1, 1, -1)
    uncertain = torch.zeros(1, 1, 4)
    _, _, _, selected_confident, _, _, _ = model._route(confident)
    _, _, _, selected_uncertain, _, _, _ = model._route(uncertain)
    assert int(selected_confident.sum()) == 2
    assert int(selected_uncertain.sum()) == 2


def test_channel_independent_jme_ablation_preserves_model_interfaces():
    config = tiny_config()
    config["chronoalpha"]["joint_multivariate_embedding"] = False
    model = ChronoAlphaModel(config, n_features=3).eval()
    x = torch.randn(2, 240, 3)

    prediction, routing = model(x, return_routing=True)
    reconstruction_loss, reconstruction_routing = model.masked_reconstruction_loss(
        x, mask_ratio=0.4
    )

    assert prediction.shape == (2,)
    assert routing.selected.shape == (2, 4, 4)
    assert reconstruction_routing.selected.shape == (2, 4, 4)
    assert torch.isfinite(reconstruction_loss)
    assert not model.joint_multivariate_embedding


def test_forward_does_not_update_balance_buffers_and_eval_is_deterministic():
    model = build_model().eval()
    x = torch.randn(2, 240, 3)
    before_bias = model.expert_bias.clone()
    before_load = model.selection_ema.clone()
    first, first_route = model(x, return_routing=True)
    second, second_route = model(x, return_routing=True)

    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first_route.selected, second_route.selected)
    torch.testing.assert_close(first_route.fusion_weights, second_route.fusion_weights)
    torch.testing.assert_close(model.expert_bias, before_bias)
    torch.testing.assert_close(model.selection_ema, before_load)


def test_only_top2_selected_resolution_experts_receive_task_gradient():
    model = build_model().train()
    model.router.logit_head[-1].weight.data.zero_()
    model.router.logit_head[-1].bias.data.copy_(
        torch.logit(torch.tensor([0.70, 0.20, 0.07, 0.03]))
    )
    model.expert_bias.zero_()
    x = torch.randn(3, 240, 3)
    model(x).sum().backward()

    for expert in model.experts[:2]:
        grad = expert.net[1].weight.grad
        assert grad is not None and grad.abs().sum() > 0
    for expert in model.experts[2:]:
        grad = expert.net[1].weight.grad
        assert grad is None or torch.count_nonzero(grad) == 0


def test_pretraining_starts_with_sparse_routing_and_no_dense_warmup():
    model = build_model().train()
    x = torch.randn(2, 240, 3)
    loss, routing = model.masked_reconstruction_loss(x, 0.3)
    loss.backward()

    assert tiny_config()["chronoalpha"]["dense_warmup_epochs"] == 0
    assert bool((routing.selected.sum(dim=-1) == 2).all())
    gate_grad = model.router.logit_head[-1].weight.grad
    assert gate_grad is not None and gate_grad.abs().sum() > 0


def test_selected_single_coarse_expert_emits_native_tokens_without_global_replication():
    model = build_model().eval()
    x = torch.randn(2, 240, 3)
    observed = torch.ones(2, 240, dtype=torch.bool)
    regions = model.regionize(x)
    observed_regions = observed.reshape(2, 4, 60)
    selected = torch.zeros(2, 4, 4, dtype=torch.bool)
    selected[..., 3] = True
    weights = selected.float()
    market_state = torch.zeros(2, 4, model.d_model)
    fused, valid, starts, lengths, counts = model._encode_and_fuse(
        regions, observed_regions, selected, weights, market_state
    )
    assert fused.shape == (2, 4, 32)
    assert valid.shape == (2, 4)
    assert counts.tolist() == [4, 4]
    assert bool((lengths == 60).all())
    torch.testing.assert_close(starts[0], torch.tensor([0, 60, 120, 180]))
    assert torch.isfinite(fused).all()


def test_count_balance_uses_smoothed_selection_share_and_deadband():
    model = build_model()
    counts = torch.tensor([8.0, 0.0, 1.0, 1.0])
    model.update_load_balance(counts)
    torch.testing.assert_close(
        model.selection_ema,
        torch.tensor([0.525, 0.125, 0.175, 0.175]),
    )
    torch.testing.assert_close(
        model.expert_bias,
        torch.tensor([-0.0075, 0.0025, 0.0025, 0.0025]),
    )
    model.update_load_balance(counts)
    torch.testing.assert_close(
        model.selection_ema,
        torch.tensor([0.6625, 0.0625, 0.1375, 0.1375]),
    )
    torch.testing.assert_close(
        model.expert_bias,
        torch.tensor([-0.0175, 0.0125, 0.0025, 0.0025]),
    )
    assert int(model.bias_updates.item()) == 2
    assert float(model.expert_bias[0]) < 0.0
    assert float(model.expert_bias[1]) > 0.0


def test_count_balance_does_not_adjust_experts_inside_band():
    model = build_model()
    model.update_load_balance(torch.tensor([0.30, 0.25, 0.25, 0.20]))
    torch.testing.assert_close(model.expert_bias, torch.zeros(4))


def test_count_balance_respects_bias_clip_after_repeated_updates():
    model = build_model()
    counts = torch.tensor([8.0, 0.0, 1.0, 1.0])
    for _ in range(100):
        model.update_load_balance(counts)
    assert bool((model.expert_bias <= model.bias_clip).all())
    assert bool((model.expert_bias >= -model.bias_clip).all())


def test_selection_share_ceiling_cannot_exceed_top2_natural_maximum():
    config = tiny_config()
    config["chronoalpha"]["maximum_selection_share"] = 0.51
    try:
        ChronoAlphaModel(config, n_features=3)
    except ValueError as error:
        assert "1 / top_k" in str(error)
    else:
        raise AssertionError("An impossible Top-2 selection ceiling was accepted")


def test_balance_mode_selects_count_statistic_only():
    counts = torch.tensor([7.0, 5.0, 3.0, 1.0])
    gate_mass = torch.tensor([4.0, 3.0, 1.0, 0.0])

    config = tiny_config()
    config["chronoalpha"]["balance_mode"] = "count_bias"
    count_based = ChronoAlphaModel(config, n_features=3)
    torch.testing.assert_close(
        count_based.select_balance_load(counts, gate_mass),
        counts,
    )

    config["chronoalpha"]["balance_mode"] = "none"
    unbalanced = ChronoAlphaModel(config, n_features=3)
    assert unbalanced.select_balance_load(counts, gate_mass) is None


def test_removed_legacy_balance_mode_is_rejected():
    config = tiny_config()
    config["chronoalpha"]["balance_mode"] = "contribution_bias"
    try:
        ChronoAlphaModel(config, n_features=3)
    except ValueError as error:
        assert "balance_mode" in str(error)
    else:
        raise AssertionError("A removed legacy balancing mode was accepted")


def test_auxiliary_load_loss_uses_global_assignments_and_trains_router_scores():
    config = tiny_config()
    config["chronoalpha"]["balance_mode"] = "auxiliary_loss"
    model = ChronoAlphaModel(config, n_features=3)
    logits = torch.tensor(
        [[[2.0, 0.0, -1.0, -2.0], [1.0, 0.5, 0.0, -0.5]]],
        requires_grad=True,
    )
    global_counts = torch.tensor([12.0, 3.0, 1.0, 0.0])
    before = model.expert_bias.clone()

    loss = model.auxiliary_load_balance_loss(logits, global_counts)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None and logits.grad.abs().sum() > 0
    torch.testing.assert_close(model.expert_bias, before)
    assert model.expert_bias.grad is None


def test_gate_mass_matches_selected_clean_affinities():
    model = build_model()
    clean_logits = torch.tensor(
        [[[2.0, 1.0, 0.0, -1.0], [0.0, 0.5, 1.0, 1.5]]]
    )
    model.expert_bias.copy_(torch.tensor([-0.5, 0.0, 0.5, 0.25]))
    _, calibrated_logits, _, selected, weights, _, gate_mass = model._route(
        clean_logits
    )

    expected = torch.zeros_like(weights)
    clean_affinity = torch.sigmoid(clean_logits)
    expected[selected] = clean_affinity[selected]
    expected = expected / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(weights, expected)
    torch.testing.assert_close(gate_mass, expected.sum(dim=(0, 1)))


def test_metis_bias_is_manual_state_while_router_scores_receive_gradients():
    model = build_model().train()
    clean_logits = torch.tensor(
        [[[2.0, 1.0, 0.0, -1.0]]], requires_grad=True
    )
    before = model.expert_bias.clone()
    *_, weights, _, gate_mass = model._route(clean_logits)
    (weights.square().sum()).backward()

    assert clean_logits.grad is not None
    assert clean_logits.grad.abs().sum() > 0
    assert model.expert_bias.grad is None
    torch.testing.assert_close(model.expert_bias, before)

    model.update_load_balance(torch.tensor([8.0, 0.0, 1.0, 1.0]))
    assert not torch.equal(model.expert_bias, before)


def test_fixed_uniform_prior_is_active_from_initialization():
    model = build_model()
    torch.testing.assert_close(model.expert_prior, torch.full((4,), 0.25))
    torch.testing.assert_close(model.selection_ema, torch.full((4,), 0.25))


def test_metis_buffers_and_finetune_groups_are_disjoint():
    model = build_model()
    parameter_names = dict(model.named_parameters())
    buffer_names = dict(model.named_buffers())
    assert "expert_bias" in buffer_names
    assert "expert_bias" not in parameter_names
    assert "expert_prior" in buffer_names
    assert "expert_prior" not in parameter_names
    assert "target_load" not in buffer_names
    assert "selection_ema" in buffer_names
    assert "selection_ema" not in parameter_names

    groups = model.finetune_parameter_groups(tiny_config()["training"])
    assert [group["name"] for group in groups] == ["head", "router", "experts", "backbone"]
    parameter_ids = [id(parameter) for group in groups for parameter in group["params"]]
    assert len(parameter_ids) == len(set(parameter_ids))
    assert id(model.expert_bias) not in parameter_ids
    assert id(model.expert_prior) not in parameter_ids


def test_masking_happens_before_every_resolution_embedding():
    model = build_model().train()
    model.router.logit_head[-1].weight.data.zero_()
    model.router.logit_head[-1].bias.data.copy_(
        torch.logit(torch.tensor([0.70, 0.20, 0.07, 0.03]))
    )
    model.expert_bias.zero_()
    captured = []
    handles = [
        expert.register_forward_pre_hook(lambda _module, args: captured.append(args[0].detach()))
        for expert in model.experts
    ]
    x = torch.ones(2, 240, 3)
    loss, routing = model.masked_reconstruction_loss(
        x, mask_ratio=0.35, dense_routing=True
    )
    for handle in handles:
        handle.remove()
    loss.backward()

    assert len(captured) == 4
    assert all((value == 0).any() for value in captured)
    assert torch.isfinite(loss)
    assert routing.patch_starts.shape == routing.valid_tokens.shape
    assert bool((routing.token_counts <= model.max_dynamic_tokens).all())


def test_vectorized_masks_reach_target_and_remain_session_safe():
    model = build_model()
    mask = model.sample_base_mask(batch_size=32, device=torch.device("cpu"), mask_ratio=0.4)
    base_atoms = model.seq_len // model.router_atom_len
    target = round(base_atoms * 0.4)
    assert mask.shape == (32, base_atoms)
    assert torch.all(mask.sum(dim=1) >= target)
    atoms_per_session = model.session_len // model.router_atom_len
    assert mask.reshape(32, model.n_sessions, atoms_per_session).shape == (32, 2, 24)


def test_checkpoint_round_trip_restores_metis_routing_state():
    model = build_model()
    model.update_load_balance(torch.tensor([8.0, 0.1, 0.7, 1.2]))
    with tempfile.TemporaryDirectory(prefix="chronoalpha-checkpoint-") as directory:
        path = Path(directory) / "checkpoint.pt"
        torch.save(
            {
                "architecture": ARCHITECTURE,
                "model_state": model.state_dict(),
                "routing_state": model.routing_state(),
            },
            path,
        )
        payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["architecture"] == ARCHITECTURE
    restored = build_model()
    restored.load_state_dict(payload["model_state"], strict=True)
    torch.testing.assert_close(restored.expert_bias, model.expert_bias)
    torch.testing.assert_close(restored.expert_prior, model.expert_prior)
    torch.testing.assert_close(restored.selection_ema, model.selection_ema)
    torch.testing.assert_close(restored.bias_updates, model.bias_updates)


def test_learnable_ranking_weights_receive_gradients_and_round_trip():
    loss_module = SpearmanAlignedLoss(
        learnable=True,
        pairwise_max_pairs=32,
        pairwise_temperature=0.05,
    )
    prediction = torch.randn(16, requires_grad=True)
    target = torch.randn(16)
    loss = loss_module(prediction, target)
    loss.backward()

    assert torch.isfinite(loss)
    assert all(parameter.grad is not None for parameter in loss_module.parameters())
    before = loss_module.effective_weights()
    restored = SpearmanAlignedLoss(learnable=True)
    restored.load_state_dict(loss_module.state_dict())
    assert before == restored.effective_weights()
    assert set(before) == {"daily_z", "rank_corr", "pairwise"}


def test_chronoalpha_rank_loss_is_nonnegative_and_weights_are_constrained():
    loss_module = ChronoAlphaRankingLoss(
        learnable=True,
        initial_weights=(0.10, 0.50, 0.40),
        min_weight=0.05,
        pairwise_max_pairs=64,
    )
    target = torch.linspace(-1.0, 1.0, 32)
    prediction = target.clone().requires_grad_(True)
    components = loss_module.component_losses(prediction, target)
    loss = loss_module(prediction, target)
    loss.backward()

    assert all(float(value.detach()) >= 0.0 for value in components.values())
    assert float(components["rank_corr"].detach()) < 1e-4
    weights = loss_module.weights().detach()
    torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
    assert bool((weights >= 0.05).all())
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()
    assert loss_module.weight_logits.grad is not None


def test_chronoalpha_eval_pair_sampling_is_deterministic():
    loss_module = ChronoAlphaRankingLoss(
        learnable=False,
        pairwise_max_pairs=128,
    ).eval()
    prediction = torch.randn(64)
    target = torch.randn(64)
    first = loss_module(prediction, target)
    torch.manual_seed(999)
    second = loss_module(prediction, target)
    torch.testing.assert_close(first, second)


def test_stratified_pairwise_sampling_is_reproducible_with_generator():
    prediction = torch.randn(64, requires_grad=True)
    target = torch.randn(64)
    first = stratified_pairwise_rank_loss(
        prediction,
        target,
        max_pairs=128,
        generator=torch.Generator().manual_seed(7),
    )
    second = stratified_pairwise_rank_loss(
        prediction,
        target,
        max_pairs=128,
        generator=torch.Generator().manual_seed(7),
    )
    torch.testing.assert_close(first, second)
    first.backward()
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()


def test_optimizer_step_does_not_modify_metis_buffers():
    model = build_model().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    before_bias = model.expert_bias.clone()
    before_prior = model.expert_prior.clone()
    before_load = model.selection_ema.clone()
    loss = model(torch.randn(4, 240, 3)).square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    torch.testing.assert_close(model.expert_bias, before_bias)
    torch.testing.assert_close(model.expert_prior, before_prior)
    torch.testing.assert_close(model.selection_ema, before_load)


def test_cpu_pretraining_and_ranking_smoke():
    model = build_model().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(6, 240, 3)
    target = torch.randn(6)

    pretrain_loss, routing = model.masked_reconstruction_loss(x, 0.25)
    optimizer.zero_grad(set_to_none=True)
    pretrain_loss.backward()
    optimizer.step()
    model.update_load_balance(routing.local_counts)

    prediction = model(x)
    rank_loss = spearman_aligned_loss(prediction, target)
    optimizer.zero_grad(set_to_none=True)
    rank_loss.backward()
    optimizer.step()
    assert torch.isfinite(pretrain_loss)
    assert torch.isfinite(rank_loss)
