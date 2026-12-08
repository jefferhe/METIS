# Data interface

The model consumes 1,200 one-minute observations with 27 fields per stock-date.
See Supplement A for price transforms, activity transforms, residual targets and chronological controls.
Set data_root and cache.dir in both training YAMLs to local paths. Training statistics are reused for validation and testing.
The public paper recipe requires complete daily sessions (data.padding=false).
Raw licensed market records and BARRA-style exposures must be supplied by the user.

## Portfolio inputs

Scores CSV: date, instrument, raw_score.
Prices Parquet: date, instrument, close, adjusted_close, factor, blocked_buy, blocked_sell.
Boolean price-limit flags are directional. adjusted_close = close * factor.
Benchmark CSV: date, benchmark_return. Include all account dates, with first-day benchmark return zero.
The benchmark calendar controls continuous account valuation, including dates without a new signal.
Instrument identifiers must be strings in all inputs.
