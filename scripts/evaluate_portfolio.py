"""Evaluate scores using the paper's buffered Top-50 protocol."""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.portfolio import prepare_market, simulate_compliant, portfolio_metrics

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--score-column', default=None)
    parser.add_argument('--prices', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / 'configs/portfolio.yaml')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    scores = pd.read_csv(args.scores, dtype={'instrument': str})
    scores['date'] = pd.to_datetime(scores['date']).dt.normalize()
    if scores.duplicated(['date', 'instrument']).any():
        raise ValueError('Scores must be unique by date and instrument')
    score_column = args.score_column or ('raw_score' if 'raw_score' in scores else 'score')
    raw = {d: g.set_index('instrument')[score_column] for d, g in scores.groupby('date')}
    market = prepare_market(pd.read_parquet(args.prices), pd.read_csv(args.benchmark))
    nav, _, turnover, cash = simulate_compliant(
        raw, 'buf', config['top_k'], config['exit_rank'],
        config['temperature'], config['nominal_purchase_cap'],
        config['buy_fee'], config['sell_fee'], config['initial_cash'], market=market)
    daily = pd.DataFrame({'nav': nav, 'turnover': turnover, 'cash_weight': cash})
    daily['return'] = nav.pct_change()
    daily.iloc[0, daily.columns.get_loc('return')] = nav.iloc[0] - 1.0
    daily.index.name = 'date'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output_dir / 'daily.csv')
    (args.output_dir / 'metrics.json').write_text(json.dumps(portfolio_metrics(nav, market['benchmark']), indent=2))

if __name__ == '__main__':
    main()
