from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from metis.checkpoints import canonical_config
from metis.models import METIS
from metis.training.predict_metis import predict_days
from metis.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def test_public_model_is_the_actual_implementation():
    assert METIS.__module__ == 'metis.models.metis'
    assert METIS.__name__ == 'METIS'
    assert not any('from ' in line and ' import METIS' in line
                   for line in (ROOT / 'src/metis/models/metis.py').read_text().splitlines())


def test_camera_ready_training_and_model_contract():
    for stage in ['pretrain', 'finetune']:
        cfg = load_config(ROOT / f'configs/metis/{stage}.yaml')
        assert cfg['frequency']['bar1m']['seq_len'] == 1200
        assert cfg['frequency']['bar1m']['lookback_days'] == 5
        assert len(cfg['features']['price_cols']) + len(cfg['features']['volume_cols']) == 27
        assert not cfg['features']['use_num_orders']
        assert cfg['metis']['patch_lens'] == [5, 15, 30, 60]
        assert cfg['metis']['top_k'] == 2
        assert cfg['metis']['routing_region_len'] == 60
        assert cfg['metis']['balance_mode'] == 'count_bias'
        assert cfg['metis']['bias_update_speed'] == 0.002
        assert cfg['model'] == dict(name='Metis', d_model=192, nhead=6, nlayers=4, dim_ff=512, dropout=0.1)
        assert cfg['training']['epochs'] == 15
        assert cfg['training']['amp_dtype'] == 'fp32'
        assert cfg['training']['allow_tf32'] is False
        assert cfg['label']['horizon_trading_days'] == 1
        assert cfg['label']['mode'] == 'exposure_residual_return'
        assert cfg['dates']['test_end'] == '2026-06-30'
    model = METIS(cfg, n_features=27)
    assert sum(p.numel() for p in model.parameters()) == 3_579_810


def test_archived_config_conversion_is_non_mutating_and_idempotent():
    archived = {'routing_archive': {'patch_lens': [5, 15], 'top_k': 2, 'routing_region_len': 60},
                'model': {'d_model': 32}}
    current = canonical_config(archived)
    assert 'metis' not in archived
    assert 'routing_archive' not in current
    assert current['metis'] == archived['routing_archive']
    assert canonical_config(current) == current
    current['metis']['patch_lens'].append(30)
    assert archived['routing_archive']['patch_lens'] == [5, 15]


def test_archived_config_conversion_rejects_ambiguous_metadata():
    routing = dict(patch_lens=[5, 15], top_k=2, routing_region_len=60)
    with pytest.raises(ValueError, match='unambiguous'):
        canonical_config({'a': routing, 'b': routing})


def test_prediction_scores_feed_both_evaluator_interfaces():
    class Builder:
        freq_keys = ['bar1m']

        def build_day(self, day):
            return dict(x_bar1m=np.array([[[1.]], [[2.]]], dtype=np.float32),
                        date=day, target_date=day + pd.Timedelta(days=1),
                        instrument=['000001', '000002'], y=np.array([.01, -.01]))

    class Model(torch.nn.Module):
        def forward(self, x):
            return x[:, 0, 0]

    frame = predict_days(Model(), Builder(), [pd.Timestamp('2024-01-02')],
                         torch.device('cpu'), True, {})
    assert frame['score'].equals(frame['raw_score'])
    assert frame['instrument'].tolist() == ['000001', '000002']
    assert frame['y'].tolist() == [.01, -.01]
    assert frame['score_rank_pct'].tolist() == [.5, 1.]


def test_release_has_no_retired_model_namespace():
    # Compose the names to keep the source tree itself free of the retired names.
    retired = ['chrono' + 'alpha', 'big' + 'alpha_fm']
    for directory in ['src', 'scripts', 'configs', 'tests', 'docs']:
        for p in (ROOT / directory).rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts:
                continue
            assert not any(name in str(p.relative_to(ROOT)).lower() for name in retired)
            if p.suffix in {'.py', '.md', '.yaml', '.sh'}:
                assert not any(name in p.read_text().lower() for name in retired), p
