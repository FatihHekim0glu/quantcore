# quantcore

Shared, torch-free honest-statistics primitives for the ML+Finance portfolio.

Single source of truth for: Sharpe (per-observation + annualized), Probabilistic &
Deflated Sharpe (Bailey & López de Prado), HAC / Newey-West, Diebold-Mariano (HAC
variance), Jobson-Korkie-Memmel, PBO via CSCV, purged + embargoed walk-forward
folds, and the canonical edge verdict gate.

Dependencies: numpy, scipy, statsmodels ONLY (torch-free; no sklearn/torch/onnx).

See `DRIFT_REPORT.md` for the survey of the pre-existing copies and the bugs fixed.
