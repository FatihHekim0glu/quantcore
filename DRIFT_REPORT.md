# quantcore DRIFT_REPORT

Survey of the honest-stats primitives reimplemented (with drift) across the
ML+Finance repos under `/Users/fatihhekimoglu/projects/`. For each primitive
this records: which repos carry a copy, the canonical/correct source chosen for
`quantcore`, and the specific drift / bugs found in the copies.

Repos surveyed: `algo-system`, `regime-hmm`, `volforecast`, `rl-trader`,
`mvts-forecast`, `fed-causal`, `hrp-portfolio`, `stock-clusters`, `gnn-stocks`.

**Headline finding.** The *core* DSR/PSR kernel (`evaluation/dsr.py`) is
byte-for-byte identical and correct in 7 repos — the extreme-value benchmark
`SR*_0`, the FULL-kurtosis PSR bracket, the single-trial collapse, the Acklam
`_norm_ppf` — and is validated to 1e-8 against an independent `scipy.stats`
reference (stock-clusters) and through a full property suite (regime-hmm). The
DRIFT is almost entirely in the **callers**: how `variance_of_trial_sharpes`
(`V`) and `n_trials` are computed before the (correct) kernel is invoked, and in
the **DM convention** (volforecast uses a different reference distribution), and
in **stale verdict docstrings** that contradict their own (correct) code.

---

## 1. Sharpe ratio (per-observation AND annualized)

| Repo | Has it | Form |
|------|--------|------|
| regime-hmm | `backtest/stats.py::sharpe_ratio` | **annualized**, `ddof=1`, EPS-guarded flat-series → NaN, `*sqrt(ppy)` |
| algo-system | `evaluation/metrics.py::oos_sharpe` | annualized, `ddof=1`, flat → NaN |
| rl-trader | `evaluation/metrics.py::oos_sharpe` | annualized, `ddof=1`, flat → NaN |
| hrp / stock-clusters / regime-hmm | `comparison.py::_per_period_sharpe` | **per-observation** (non-annualized), flat → `0.0` |

**Canonical source chosen:** regime-hmm `backtest/stats.py::sharpe_ratio` for the
annualized form; the per-observation form is exposed explicitly as a separate
function (`sharpe_ratio(..., periods_per_year=1)` gives per-observation). Both
are needed: PSR/DSR/Memmel consume the **per-observation** Sharpe; the metrics /
verdict reporting consumes the **annualized** one. The libraries were NOT explicit
about which Sharpe each consumer wanted — the per-observation vs annualized split
is the most common silent footgun (`comparison._per_period_sharpe` returns
per-obs and then annualizes with `*sqrt(252)` only inside the bootstrap).

**Drift / bugs:**
- Flat-series convention differs: `metrics.oos_sharpe` returns **NaN**;
  `comparison._per_period_sharpe` returns **0.0**. quantcore standardizes on NaN
  for the public `sharpe_ratio` (an undefined estimate is NaN, not a real 0), and
  keeps an internal `0.0`-returning helper only where Memmel needs a finite value.
- regime-hmm uses an `EPS` floor (`sigma <= EPS → NaN`); the metrics copies use
  `sigma <= 0.0`. quantcore uses the EPS floor (rejects numerically-flat series).

---

## 2. PSR — Probabilistic Sharpe Ratio (Bailey & López de Prado)

| Repo | Has it | Notes |
|------|--------|-------|
| regime-hmm, algo-system, rl-trader, mvts-forecast, hrp-portfolio, stock-clusters, gnn-stocks, volforecast | `evaluation/dsr.py::probabilistic_sharpe_ratio` | identical kernel |

**Canonical source chosen:** regime-hmm / algo-system / stock-clusters
`evaluation/dsr.py::probabilistic_sharpe_ratio` (byte-identical across all). It
uses the **FULL (non-excess) kurtosis** bracket
`1 - skew*SR + (kurt-1)/4 * SR^2` (Gaussian `kurt=3` → coefficient `0.5`), the
canonical Bailey-LdP form, and validates against `scipy.stats.norm.cdf` to 1e-8
in stock-clusters' parity oracle.

**Drift / bugs:** none material in the kernel. The one footgun the code
explicitly guards is the **excess-vs-full kurtosis mix-up** (a Gaussian must give
`kurtosis=3`, not `0`); the docstring rejects the excess form. quantcore preserves
the FULL-kurtosis convention and documents it loudly. PSR ∈ [0, 1] is asserted in
the property suite.

---

## 3. DSR — Deflated Sharpe Ratio (+ V helper + effective_n_trials)

### 3a. The `deflated_sharpe_ratio` kernel (the SR*_0 benchmark)

| Repo | Has it | Kernel correct? |
|------|--------|-----------------|
| regime-hmm, algo-system, rl-trader, mvts-forecast, hrp-portfolio, stock-clusters, gnn-stocks, volforecast | `evaluation/dsr.py::deflated_sharpe_ratio` | **yes — identical** |

All 8 implement the extreme-value benchmark exactly as required:
`SR*_0 = sqrt(V) * [(1-γ)·z(1-1/N) + γ·z(1-1/(N·e))]` with `γ` = Euler-Mascheroni,
the single-trial (`N==1`) and zero-`V` collapse to `benchmark=0` (DSR → PSR), and
non-increasing-in-`n_trials` monotonicity. **Canonical source: regime-hmm
`evaluation/dsr.py`** (validated by both the scipy-reference parity in
stock-clusters AND the property suite in regime-hmm).

### 3b. `variance_of_trial_sharpes` (V) — THE MAIN DRIFT

| Repo (caller) | How V is computed | Verdict |
|---------------|-------------------|---------|
| regime-hmm | `analysis.py::_trial_sharpe_variance` — **real cross-trial variance** (re-charges OOS stream across the swept `cost_grid`, takes `var` of per-obs Sharpes; `0.0` only as a final degenerate guard) | **CANONICAL** |
| hrp-portfolio | `cli.py` — **real** `np.var(trial_per_obs_sharpes, ddof=1)`, with analytic fallback `(1 + 0.5·SR²)/n` | correct (good) |
| rl-trader | `train.py` / `serve.py` — **real** seed-dispersion variance `np.var(per_seed_sharpes)` | correct |
| gnn-stocks | `train.py`/`cli.py::_dsr_safe` — analytic per-trial SR variance `(1 + 0.5·SR²)/n` (proxy, NOT cross-trial) | acceptable proxy, but not the cross-trial V |
| **mvts-forecast** | `train.py`/`serve.py` — `variance_of_trial_sharpes = 1.0 / max(n_obs, 2)` | **BUG: V hardcoded to 1/n** |
| **volforecast** | `backtest/overlay.py` — `variance_of_trial_sharpes = 1.0` | **BUG: V hardcoded to 1.0** |
| **stock-clusters** | `cli.py` — `variance_of_trial_sharpes = 0.0` | **BUG: V hardcoded to 0.0 → DSR silently collapses to PSR (no deflation at all)** |

**The three load-bearing bugs.** A hardcoded `V` defeats the deflation:
- `V = 0.0` (stock-clusters CLI) → `sqrt(V)=0` → `benchmark=0` → **DSR == PSR**, i.e.
  the multiple-testing correction is *silently disabled* even though `n_trials > 1`.
- `V = 1.0` (volforecast) → an arbitrary, non-data-driven deflation magnitude.
- `V = 1/n` (mvts-forecast) → `V` shrinks with sample size, which is the *opposite*
  of the cross-trial dispersion the benchmark needs.

**quantcore fix:** ship the kernel that *takes* a real `V`, PLUS a helper
`variance_of_trial_sharpes(trial_sharpes)` that computes the genuine cross-trial
`np.var(..., ddof=1)` from a set/matrix of trial Sharpes (sourced from
hrp/rl-trader's real-variance pattern), PLUS an analytic
`expected_sharpe_variance(observed_sharpe, n_obs)` = `(1 + 0.5·SR²)/n`
(gnn-stocks/hrp fallback) for the single-series case. Callers must pass a real V,
never a constant.

### 3c. `effective_n_trials`

| Repo | Has it | Notes |
|------|--------|-------|
| regime-hmm | `evaluation/verdict.py::effective_n_trials(n_states, n_features, n_cost)` | **CANONICAL** — product of swept axes, each floored ≥1, guard against silent collapse to 1 |
| stock-clusters | `pipeline.py::_dsr_trial_count` | same idea (product of 5 axes, each `max(1, ·)`) |
| rl-trader, mvts-forecast, gnn-stocks | `train.py::n_effective_trials` | per-project hardcoded products (`#seeds`, `#models`, `#graph×#model×#hp`) |

**Canonical:** regime-hmm `effective_n_trials`, generalized in quantcore to a
variadic `effective_n_trials(*grid_axis_sizes)` that multiplies an arbitrary set
of swept-axis sizes (each must be ≥1) — the honest "FULL grid" count. The repos
agree on the *concept* (product of every swept axis) but each hardcodes its own
axis list; the bug pattern to avoid is **`n_trials` collapsed to 1** (which would
make the DSR equal the plain PSR — same failure mode as `V=0`).

---

## 4. HAC / Newey-West long-run variance

| Repo | Has it | Notes |
|------|--------|-------|
| fed-causal | `evaluation/hac.py::newey_west_se` | **"Copied verbatim … parity to the reference holds to 1e-10"** |
| algo-system | `evaluation/hac.py::newey_west_se` | identical |
| rl-trader, gnn-stocks, mvts-forecast | `evaluation/metrics.py::hac_standard_error` | identical algorithm (Bartlett + Andrews lag) |
| volforecast | `evaluation/tests.py::newey_west_lrv` | returns the **long-run variance ω̂**, NOT the SE-of-the-mean `sqrt(ω̂/T)` |

**Canonical source chosen:** fed-causal / algo-system `evaluation/hac.py`
(`newey_west_se` returns `sqrt(ω̂/T)`, the SE of the sample mean; `andrews_lag`
= `ceil(4·(T/100)^(2/9))`; Bartlett weight `1 - h/(lag+1)`; ω̂ floored at 0).
Explicitly tagged "parity to reference holds to 1e-10" in fed-causal.

**Drift:** volforecast's `newey_west_lrv` returns ω̂ (the variance), not the
standard error `sqrt(ω̂/T)` — a different return convention (off by `1/sqrt(T)`
and a square). quantcore ships BOTH explicitly: `newey_west_lrv(x)` → ω̂ and
`newey_west_se(x)` → `sqrt(ω̂/T)`, so neither convention is ambiguous. At lag 0
the estimator reduces to the iid variance (`gamma0`), asserted in the property
suite.

---

## 5. Diebold-Mariano test (with HAC variance) — ⚠ MATERIAL CONVENTION SPLIT

| Repo | Reference dist | Small-sample corr. | Sign convention | Return |
|------|----------------|--------------------|-----------------|--------|
| algo-system | **Normal** (`erfc`) | none | positive favours system | `(stat, pvalue)` |
| rl-trader | Normal | none | positive favours model | `(stat, pvalue)` |
| gnn-stocks | Normal | none | positive favours model (skill) | `(stat, pvalue)` |
| mvts-forecast | Normal | none | **negative** favours model (loss differential) | `(stat, pvalue)` |
| **volforecast** | **Student-t (T-1 df)** | **Harvey-Leybourne-Newbold** `sqrt((T-1)/T)` | negative favours model | `DMResult` dataclass |

⚠ **FLAGGED — two materially different DM implementations.** Four repos use the
**asymptotic Normal** reference with HAC denominator and no small-sample
correction. volforecast uses the **Student-t(T-1)** reference WITH the
Harvey-Leybourne-Newbold (1997) small-sample correction. On finite samples these
give **different p-values** (Student-t has fatter tails → larger p for the same
statistic; the HLN factor `sqrt((T-1)/T)` shrinks the statistic). This is NOT a
bug in either — they are two defensible conventions — but they DO NOT agree
numerically.

**Decision (flagged for verification):** quantcore ships the **Normal-reference,
HAC-denominator** DM as the primary `diebold_mariano(...)` (the 4-repo majority,
matches algo-system which is the most complete evaluation layer), and ADDITIONALLY
exposes an optional `hln_correction: bool = False` + `reference: {"normal","t"}`
so volforecast's exact behaviour is reproducible by passing
`hln_correction=True, reference="t"`. The default (`normal`, no HLN) is what the
verdict gate and the DM-favours helpers assume. **Sign is caller-controlled:** the
function returns a signed statistic for the differential `a - b`; whether
"positive favours a" or "negative favours a" depends on whether the inputs are a
performance series (higher better) or a loss series (lower better). quantcore does
NOT bake a sign into the test; the `dm_favours_*` helper takes an explicit
`greater_is_better` flag.

**Other drift:** the degeneracy guard (scale-aware `ptp <= 1e-12·scale` →
return `(0,1)` if mean≈0 else raise) is identical across the 4 Normal repos and
is preserved.

---

## 6. Jobson-Korkie-Memmel Sharpe-difference test

| Repo | Has it | Notes |
|------|--------|-------|
| hrp-portfolio | `evaluation/comparison.py::jobson_korkie_memmel` | "Validated against Memmel (2003) closed form to 1e-8" |
| regime-hmm | `evaluation/comparison.py::jobson_korkie_memmel` | identical |
| stock-clusters | `evaluation/comparison.py::jobson_korkie_memmel` | identical |

**Canonical source chosen:** hrp-portfolio / regime-hmm
`evaluation/comparison.py::jobson_korkie_memmel`. Uses Memmel's (2003) corrected
variance of the Sharpe difference,
`Var(SR_a - SR_b) = (1/T)·[2 - 2ρ + ½(SR_a² + SR_b² - 2·SR_a·SR_b·ρ²)]`,
per-**period** (non-annualized) Sharpes, asymptotically standard-normal. Degenerate
zero-variance → returns `1.0` (no evidence against null). Validated to 1e-8 in the
parity suite.

**Drift:** none material — the three copies are identical. Note: the Memmel
variance uses **per-observation** Sharpes (NOT annualized); annualizing here would
be a (latent) bug, which is why quantcore's Memmel computes per-obs Sharpes
internally and never annualizes. The bootstrap CI partner
(`block_bootstrap_sharpe_gap`, Politis-Romano stationary bootstrap) is also
ported as a companion since it shares the alignment helper.

---

## 7. PBO via CSCV (Combinatorially-Symmetric Cross-Validation)

| Repo | Has it | Notes |
|------|--------|-------|
| algo-system | `evaluation/pbo.py::probability_of_backtest_overfitting` | **ONLY full implementation** — returns `PBOResult(pbo, logits, n_partitions, n_configs, n_splits)` |

**Canonical source chosen:** algo-system `evaluation/pbo.py` (the sole
implementation). Bailey et al. (2017) CSCV: split T bars into S contiguous blocks,
form all C(S, S/2) symmetric IS/OOS partitions, find IS-best config (highest IS
Sharpe), map its OOS rank → relative rank `ω ∈ (0,1)` → logit
`λ = ln(ω/(1-ω))`; PBO = `P(λ ≤ 0)`. Flat-config Sharpe → `-inf` (always ranks
last). Rank uses average-tie 1-based rank `/ (N+1)` so the logit is finite.

**Drift:** none (single source). No other repo reimplements PBO — the other repos
gate on DSR+DM only; only algo-system (the grid-search system) needs PBO, and the
verdict gate makes PBO conditional ("where a grid is selected").

---

## 8. Purged + embargoed walk-forward fold generation

| Repo | Has it | Notes |
|------|--------|-------|
| regime-hmm | `backtest/walk_forward.py::walk_forward_backtest` | full leakage-guarded engine: IS fit → `shift(1)` apply → `purge` boundary + `embargo` (= return horizon) gap |
| hrp-portfolio | `backtest/walk_forward.py` | same engine |
| rl-trader, gnn-stocks | `walk_forward.py` | fold-index generators |
| stock-clusters | `backtest/walk_forward.py` | same |

**Canonical source chosen:** regime-hmm `backtest/walk_forward.py`. The
leakage-free recipe: in-sample window ends strictly before rebalance position `t`;
`gap = purge + embargo`; first rebalance at `lookback_window + gap`; weights
applied via `signal.ffill().shift(1)` so a return at row `s` is earned with weights
decided strictly before `s`. For quantcore the **pure fold-index generator** is
extracted (`purged_walk_forward_folds(n_obs, ...)` yielding
`(train_slice, test_slice)` with purge+embargo) since the full allocator-driven
engine is project-specific (it needs pandas panels + cost models). The fold
geometry — `gap = purge + embargo`, no train/test overlap, embargo = return
horizon — is the load-bearing, reusable part.

**Drift:** the repos broadly agree on geometry; the only "drift" is that the full
engines are coupled to project-specific allocators/cost-models, so the pure
fold-index generator was not factored out anywhere — quantcore creates it.

---

## 9. Canonical edge-VERDICT gate

| Repo | DSR gate in CODE | DSR gate claim in DOCSTRING | PBO? | DM/Memmel? |
|------|------------------|------------------------------|------|------------|
| algo-system | `deflated_sharpe > 1 - alpha` (✓ 0.95) | correct | ✓ `pbo < 0.5` | DM (normal) |
| mvts-forecast | `deflated_sharpe >= 0.95` (✓) | correct | — | DM (normal) |
| gnn-stocks | `deflated_sharpe >= 0.95` (✓) | correct | — | DM (normal) |
| **rl-trader** | `deflated_sharpe > 1 - alpha` (✓ in code) | **STALE: header says "DSR > 0" / "strictly positive"** | — | DM (normal) |
| **regime-hmm** | `deflated_sharpe < dsr_threshold (0.95)` for EDGE, but ALSO a `deflated_sharpe > 0.0` *guard* | mixed | — | Memmel |
| **hrp-portfolio** | `deflated_sharpe < 0.95` → no-edge (✓ gate at 0.95) | correct | — | Memmel + bootstrap CI |
| fed-causal | n/a (placebo + HAC + multiple-testing + DiD spread) | — | — | HAC + BH/RW |

**Canonical source chosen:** algo-system `evaluation/verdict.py::system_has_edge`.
It is the only one that combines **all three** gates the spec asks for:
`edge = (DM significant AND signed for system) AND (DSR > 1 - alpha) AND (PBO < 0.5)`.
quantcore ships `edge_verdict(...)` with exactly this rule, `alpha=0.05` default
(DSR gate `> 1-alpha = 0.95`), and PBO **optional** (`pbo=None` → PBO gate skipped,
for the no-grid case; `pbo` supplied → gate `pbo < 0.5`).

**Drift / bugs found:**
- ⚠ **rl-trader verdict docstring is STALE**: the module header and class docstring
  say the DSR gate is "strictly positive" / "`deflated_sharpe > 0`", but the *code*
  correctly uses `deflated_sharpe > (1.0 - alpha)`. A reader trusting the docstring
  would re-introduce the `>0` bug. quantcore's single source removes the ambiguity.
- ⚠ **regime-hmm** carries BOTH a `deflated_sharpe > 0.0` honest-null *guard* AND a
  `deflated_sharpe >= 0.95` *threshold* (three-state verdict: NO_EDGE / MARGINAL /
  EDGE). The `> 0` guard is a fast-fail, not the edge gate — the actual EDGE gate is
  `>= 0.95`. This is correct but easy to misread as a `>0` edge gate.
- The classic bug the spec warns about — **DSR gate `> 0` instead of `>= 1-alpha`** —
  is NOT present in any repo's *code* (only in rl-trader's stale *docstring*). All
  edge gates correctly use 0.95. quantcore pins this with a truth-table test.
- **n_trials honesty** and **V honesty** are the real verdict-upstream bugs (see §3b):
  a verdict fed a DSR computed with `V=0` (stock-clusters) is structurally unable to
  deflate, so the gate is correct but the *input* is poisoned. quantcore fixes this
  at the source by shipping the real-V helper.

---

## Summary of load-bearing bugs fixed in quantcore

1. **`V` hardcoded** (`0.0` stock-clusters / `1.0` volforecast / `1/n` mvts-forecast)
   → ship a real cross-trial-variance helper; the kernel demands a real `V`.
2. **`V=0` silently collapses DSR→PSR** → documented + property-tested; the helper
   never returns a constant.
3. **rl-trader stale docstring** claiming `DSR > 0` (code is correct at `> 1-alpha`)
   → single canonical source with the gate documented once, correctly.
4. **DM convention split** (Normal vs Student-t+HLN) → FLAGGED; ship Normal default
   + opt-in HLN/t so both are reproducible, never silently mixed.
5. **HAC return convention** (SE-of-mean vs raw LRV) → ship both, explicitly named.
6. **n_trials collapse to 1** → variadic `effective_n_trials(*axes)`, each ≥1.
