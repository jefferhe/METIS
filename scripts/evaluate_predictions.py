"""Evaluate daily IC, RankIC and their unannualized information ratios."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bigalpha_fm.training.metrics import pearson_corr, rank_corr, icir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--score-column', default='score')
    parser.add_argument('--target-column', default='y')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.scores, dtype={'instrument': str})
    frame['date'] = pd.to_datetime(frame['date']).dt.normalize()
    if frame.duplicated(['date', 'instrument']).any():
        raise ValueError('Predictions must be unique by date and instrument')
    rows = []
    for date, group in frame.groupby('date'):
        values = group[[args.score_column, args.target_column]].to_numpy(float)
        values = values[np.isfinite(values).all(axis=1)]
        rows.append({'date': date, 'stocks': len(values),
                     'IC': pearson_corr(values[:, 0], values[:, 1]),
                     'RankIC': rank_corr(values[:, 0], values[:, 1])})
    daily = pd.DataFrame(rows, columns=['date', 'stocks', 'IC', 'RankIC'])
    result = {'IC': daily['IC'].mean(), 'ICIR': icir(daily['IC']),
              'RankIC': daily['RankIC'].mean(), 'RankICIR': icir(daily['RankIC'])}
    result = {key: float(value) if np.isfinite(value) else None for key, value in result.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output_dir / 'daily.csv', index=False)
    (args.output_dir / 'metrics.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
