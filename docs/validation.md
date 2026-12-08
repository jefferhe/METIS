# Release validation

The refactored release passed 56 CPU tests and seven CLI entry-point checks.
A wheel was built, installed into an isolated target and imported outside the
source checkout. Every Python source module is present in the wheel.

The archived trained checkpoint loads with strict state-dict matching. On real
2-stock, 1,200-minute, 27-field input, predictions are bitwise identical to the
archived implementation. Masked-reconstruction losses and gradients are also
identical. A four-stock ranking loss, its gradients and an AdamW update match
the archived implementation exactly.

The relocated account simulator matches the executed camera-ready simulator
on 12 real account dates, with zero difference in NAV, daily return, turnover
and cash weight. These checks validate the refactor and account implementation;
they do not constitute a new multi-year model training run.

The machine-readable record is `validation.json`.
