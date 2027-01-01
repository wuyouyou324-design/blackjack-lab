# Blackjack Lab — ML Improvement Phase Report

## 1. Datasets (Zero Overlap, Verified Zero Leakage)
- **`ml_artifacts/datasets/stratified_v1/`** (`dataset_v1.1`, `n=4,000`, `2,000` MC sims, `seed=3030..3033` merged):
  - Splits: `train=2,847` | `val=589` | `test=564`
  - Strata (exact quotas): `hard_4_11=20.0%`, `hard_12_16=18.0%`, `hard_17_21=16.0%`, `pair=16.0%`, `soft=16.0%`, `split_subhand=14.0%`
  - Dealer `2–6`: `38.7%` (vs `32.7%` in `formal_6d`) | Double legal rate: `80.87%`
  - Label precision: MC action SE mean **`0.027240`** (vs `0.053732` in `formal_6d`)
  - Dropped duplicates: `4` | Excluded overlap with `unseen_eval_v1`: **`0`** | Zero leakage: **`True`**
- **Known limitation of `stratified_v1` canonical group split**: With `592` unique canonical groups across `4,000` samples, random group hashing placed `34.8%` `soft` and only `3.7%` `pair` (0 `pair 10`, 0 `pair A`) into `test`, while `val` received `31.2%` `hard_12_16`. Therefore `unseen_eval_v1` (`n=150`, `2,000` sims, zero overlap) is reported alongside `stratified_v1/test` and `formal_6d/test`.
- **Untouched baselines**: `ml_artifacts/long_runs/{supervised,dqn,tabular_q}`, `ml_artifacts/datasets/{formal_6d,unseen_eval_v1}`, and `ml_artifacts/experiments/sup_multiseed/` were never overwritten.

## 2. Multi-Seed Supervised NN Comparison (3 Seeds: `2026, 2027, 2028`)

| Model / Training Data | `unseen_eval_v1` Mean Regret | p95 | Agree (Strict / Noise) | EV MAE | `formal_6d_test` Mean Regret | `stratified_v1_test` Mean Regret |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old `formal_6d` Baseline | `0.0423 ± 0.0047` | `0.2086` | `77.33% / 79.33%` | `0.1954` | `0.0330 ± 0.0074` | `0.0243 ± 0.0037` |
| `strat_v1` A: Baseline | `0.0314 ± 0.0137` | `0.1809` | `80.67% / 83.11%` | `0.1134` | `0.0131 ± 0.0121` | `0.0401 ± 0.0107` |
| `strat_v1` B: Regret-Weighted | **`0.0282 ± 0.0117`** | **`0.1431`** | **`81.78% / 84.89%`** | **`0.1100`** | `0.0167 ± 0.0176` | `0.0442 ± 0.0081` |
| `strat_v1` C: EV+Regret Combined | `0.0320 ± 0.0116` | `0.1737` | `80.00% / 83.11%` | `0.1195` | **`0.0103 ± 0.0056`** | `0.0421 ± 0.0059` |

- Selected strictly by `val` mean regret (never peeking at `test`/`unseen`): **`regret_weighted` `seed=2028`** (`val_regret=0.0074`, `agree=92.19%`).
- Paired tests (seed 2026, `n=150`, `unseen_eval_v1`):
  - `B − A`: `-0.0030` (`SE=0.0033`, `p=0.3707`, `insufficient_evidence`)
  - `C − A`: `-0.0016` (`SE=0.0026`, `p=0.5217`, `insufficient_evidence`)

## 3. DQN Controlled Experiments (`8,000` ep, 2 seeds for B/C) & Live 2,000-Shoe Validation

| Model | `unseen_eval_v1` Mean Regret | p95 | Agree | Live 2,000-Shoe Reward (±SE) | Replay Split / Double Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DQN A: Old Baseline | `0.1007` | `0.5392` | `60.00%` | `-0.1340 (±0.0242)` | `3.6% / 16.0%` |
| DQN B: Double DQN (2-seed) | `0.1073 ± 0.0011` | `0.5321` | `59.33%` | `-0.1185 (±0.0236)` (s2026) | `3.5% / 16.9%` |
| DQN C: Sup-Init + Double DQN (2-seed) | **`0.0525 ± 0.0028`** | **`0.3116`** | **`72.00%`** | **`-0.0935 (±0.0238)`** (s2026) | `2.6% / 6.7%` |

- Paired tests on `unseen_eval_v1` (seed 2026):
  - `B − A`: `+0.0073` (`p=0.6873`, `insufficient_evidence`)
  - `C − A`: **`-0.0461`** (`95% t-CI [-0.0799, -0.0123]`, `p=0.0078`, **`statistically_distinguishable`**)
  - `C − B`: **`-0.0535`** (`95% t-CI [-0.0864, -0.0206]`, `p=0.0016`, **`statistically_distinguishable`**)

## 4. Tabular Q Coverage & Default-Action Ablation

| Variant | States | Visits `<=3` | Visits `>=11` | `unseen_eval_v1` Regret | `0_unseen` Regret | Live 2,000-Shoe Reward |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: Old v1 (`first_legal`) | `3,319` | `56.3%` | `14.1%` | `0.1771` | `0.2392` (`err=62.9%`) | `-0.1740 (±0.0258)` |
| B: v1 + Safe Default (`conservative_blackjack`) | `3,319` | `56.3%` | `14.1%` | **`0.1126`** | **`0.0593`** (`err=31.4%`) | `-0.1520 (±0.0246)` |
| C: v2 Compact+Split (`30k` ep) | **`2,112`** | **`33.3%`** | **`41.5%`** | `0.1144` | `0.0648` (`err=32.1%`) | **`-0.1030 (±0.0231)`** |

- Paired tests on `unseen_eval_v1`:
  - `B − A`: **`-0.0645`** (`95% t-CI [-0.1085, -0.0206]`, `p=0.0043`, **`statistically_distinguishable`**)
  - `C − A`: **`-0.0627`** (`95% t-CI [-0.1230, -0.0025]`, `p=0.0414`, **`statistically_distinguishable`**)

## 5. Artifacts
- Dataset: `ml_artifacts/datasets/stratified_v1/`
- Checkpoints: `ml_artifacts/improvements/{supervised,dqn,tabular_q}/`
- Reports & SVG charts: `ml_artifacts/evaluations/improvement_phase/`
  - `improvement_summary.json`
  - `unseen_eval_v1/regret_report.{json,md}` & `charts/*.svg`
  - `stratified_v1_test/regret_report.{json,md}` & `charts/*.svg`
  - `formal_6d_test/regret_report.{json,md}` & `charts/*.svg`
  - `charts/improvement_paired_regret.svg`
- Registry: `ml_artifacts/registry.json` (`14` total entries)
