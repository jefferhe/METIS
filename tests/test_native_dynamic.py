from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from bigalpha_fm.models.chronoalpha import ARCHITECTURE, ChronoAlphaModel


def tiny_config(bucket_size: int = 1) -> dict:
    return {
        "frequency": {
            "bar1m": {
                "lookback_days": 1,
                "bars_per_day": 240,
                "seq_len": 240,
                "session_lengths": [120, 120],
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
            "attention_bucket_size": bucket_size,
            "balance_mode": "count_bias",
            "aux_balance_weight": 0.01,
            "bias_update_speed": 0.01,
            "selection_ema_decay": 0.5,
            "bias_clip": 0.2,
            "minimum_selection_share": 0.10,
            "maximum_selection_share": 0.45,
            "expert_prior": [0.25] * 4,
            "mask_span_lens": [5, 15, 30, 60],
        },
        "model": {
            "d_model": 32,
            "nhead": 4,
            "nlayers": 2,
            "dim_ff": 64,
            "dropout": 0.0,
        },
        "training": {
            "head_lr": 1e-3,
            "router_lr": 1e-3,
            "experts_lr": 1e-3,
            "backbone_lr": 1e-3,
        },
    }


class DeterministicExpert(nn.Module):
    def __init__(self, patch_len: int, d_model: int):
        super().__init__()
        self.patch_len = patch_len
        self.d_model = d_model

    def forward(self, regions: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        n_patches = regions.shape[1] // self.patch_len
        values = torch.arange(
            n_patches,
            device=regions.device,
            dtype=regions.dtype,
        ) + float(self.patch_len)
        output = regions.new_zeros(regions.shape[0], n_patches, self.d_model)
        output[..., 0] = values.unsqueeze(0)
        return output


class NativeDynamicTokenizationTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)

    def test_region_partition_is_session_safe(self) -> None:
        model = ChronoAlphaModel(tiny_config(), n_features=3)
        timeline = torch.arange(240, dtype=torch.float32).view(1, 240, 1).expand(-1, -1, 3)
        regions = model.regionize(timeline)
        self.assertEqual(regions.shape, (1, 4, 60, 3))
        torch.testing.assert_close(
            regions[0, :, 0, 0],
            torch.tensor([0.0, 60.0, 120.0, 180.0]),
        )
        for patch_len in model.patch_lens:
            patches = model.resolution_patchify(timeline, patch_len)
            self.assertEqual(patches.shape, (1, 4, 60 // patch_len, patch_len, 3))
            torch.testing.assert_close(
                patches[0, 1, 0, :, 0],
                torch.arange(60, 60 + patch_len, dtype=torch.float32),
            )
            torch.testing.assert_close(
                patches[0, 2, 0, :, 0],
                torch.arange(120, 120 + patch_len, dtype=torch.float32),
            )

    def test_ancestor_alignment_uses_selected_finest_grid(self) -> None:
        model = ChronoAlphaModel(tiny_config(), n_features=3)
        model.experts = nn.ModuleList(
            [DeterministicExpert(length, model.d_model) for length in model.patch_lens]
        )
        model.duration_embedding.weight.data.zero_()
        for parameter in model.market_state_projection.parameters():
            parameter.data.zero_()
        regions = torch.zeros(1, model.n_regions, 60, 3)
        observed = torch.ones(1, model.n_regions, 60, dtype=torch.bool)
        selected = torch.zeros(1, model.n_regions, 4, dtype=torch.bool)
        selected[..., 1] = True
        selected[..., 3] = True
        weights = selected.to(torch.float32) * 0.5
        market_state = torch.zeros(1, model.n_regions, model.d_model)
        tokens, valid, starts, lengths, counts = model._encode_and_fuse(
            regions,
            observed,
            selected,
            weights,
            market_state,
        )
        self.assertEqual(counts.tolist(), [16])
        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(
            tokens[0, :4, 0],
            torch.tensor([37.5, 38.0, 38.5, 39.0]),
        )
        torch.testing.assert_close(starts[0, :4], torch.tensor([0, 15, 30, 45]))
        torch.testing.assert_close(lengths[0, :4], torch.full((4,), 15))

    def test_mixed_lengths_are_bucketed_without_fixed_grid_attention(self) -> None:
        model = ChronoAlphaModel(tiny_config(bucket_size=1), n_features=3).eval()
        regions = torch.randn(2, model.n_regions, 60, 3)
        observed = torch.ones(2, model.n_regions, 60, dtype=torch.bool)
        selected = torch.zeros(2, model.n_regions, 4, dtype=torch.bool)
        selected[0, :, 2:] = True
        selected[1, :, :2] = True
        weights = selected.to(torch.float32) * 0.5
        market_state = torch.zeros(2, model.n_regions, model.d_model)
        tokens, valid, starts, lengths, counts = model._encode_and_fuse(
            regions,
            observed,
            selected,
            weights,
            market_state,
        )
        self.assertEqual(counts.tolist(), [8, 48])
        exact, native_pairs, executed_pairs, fixed_pairs = model._encode_bucketed(
            tokens,
            valid,
            starts,
            lengths,
            counts,
        )
        self.assertEqual(native_pairs.item(), 8**2 + 48**2)
        self.assertEqual(executed_pairs.item(), native_pairs.item())
        self.assertEqual(fixed_pairs.item(), 2 * 48**2)
        self.assertLess(executed_pairs.item(), fixed_pairs.item())

        model.attention_bucket_size = 0
        padded, _, padded_pairs, _ = model._encode_bucketed(
            tokens,
            valid,
            starts,
            lengths,
            counts,
        )
        torch.testing.assert_close(exact[0, :8], padded[0, :8], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(exact[1, :48], padded[1, :48], atol=1e-5, rtol=1e-5)
        self.assertEqual(padded_pairs.item(), 2 * 48**2)

    def test_bias_selects_but_clean_affinity_fuses(self) -> None:
        model = ChronoAlphaModel(tiny_config(), n_features=3)
        clean_logits = torch.tensor([[[4.0, 3.0, 2.0, 1.0]]])
        model.expert_bias.copy_(torch.tensor([-2.0, -2.0, 2.0, 2.0]))
        clean, calibrated, _, selected, weights, _, _ = model._route(clean_logits)
        self.assertEqual(selected[0, 0].tolist(), [False, False, True, True])
        expected = clean[0, 0, 2:] / clean[0, 0, 2:].sum()
        torch.testing.assert_close(weights[0, 0, 2:], expected)
        torch.testing.assert_close(calibrated, clean + model.expert_bias.view(1, 1, -1))

    def test_router_prior_and_selection_ema_are_independent_buffers(self) -> None:
        config = tiny_config()
        config["chronoalpha"]["expert_prior"] = [0.15, 0.40, 0.30, 0.15]
        model = ChronoAlphaModel(config, n_features=3)
        torch.testing.assert_close(
            model.expert_prior,
            torch.tensor([0.15, 0.40, 0.30, 0.15]),
        )
        torch.testing.assert_close(model.selection_ema, torch.full((4,), 0.25))
        counts = torch.tensor([0.10, 0.50, 0.25, 0.15])
        model.update_load_balance(counts)
        expected_ema = 0.5 * torch.full((4,), 0.25) + 0.5 * counts
        torch.testing.assert_close(model.selection_ema, expected_ema)

    def test_pretraining_ranking_and_checkpoint_round_trip(self) -> None:
        model = ChronoAlphaModel(tiny_config(), n_features=3).train()
        x = torch.randn(3, 240, 3)
        loss, routing = model.masked_reconstruction_loss(x, mask_ratio=0.25)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        selected_experts = routing.selected.any(dim=(0, 1))
        for expert_index, expert in enumerate(model.experts):
            gradients = [p.grad for p in expert.parameters() if p.requires_grad]
            if bool(selected_experts[expert_index]):
                self.assertTrue(any(grad is not None and bool(grad.abs().sum() > 0) for grad in gradients))
            else:
                self.assertTrue(all(grad is None or bool(grad.abs().sum() == 0) for grad in gradients))
        prediction, rank_routing = model(x, return_routing=True)
        self.assertEqual(prediction.shape, (3,))
        self.assertTrue(bool((rank_routing.token_counts <= model.max_dynamic_tokens).all()))
        self.assertTrue(bool((rank_routing.token_counts >= model.n_regions).all()))
        self.assertLessEqual(
            rank_routing.executed_attention_pairs.item(),
            rank_routing.fixed_grid_attention_pairs.item(),
        )

        model.update_load_balance(routing.local_counts)
        with tempfile.TemporaryDirectory(prefix="metis-native-") as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"architecture": ARCHITECTURE, "model_state": model.state_dict()}, path)
            restored = ChronoAlphaModel(tiny_config(), n_features=3)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["architecture"], ARCHITECTURE)
            restored.load_state_dict(payload["model_state"], strict=True)
            torch.testing.assert_close(restored.expert_bias, model.expert_bias)
            torch.testing.assert_close(restored.selection_ema, model.selection_ema)


if __name__ == "__main__":
    unittest.main()
