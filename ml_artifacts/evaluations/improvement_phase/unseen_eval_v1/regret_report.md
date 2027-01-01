# Blackjack Lab — Regret-First Evaluation Report

- **Dataset**: `ml_artifacts/datasets/unseen_eval_v1` (`dataset_v1.1`, split=`unseen`, n=150: exact=73, hybrid/MC=77)
- **Oracle**: `Blackjack 1.1` (`mode=auto`, `num_simulations=2000`, MC action mean SE=`0.025862`, max SE=`0.053881`)
- **Leakage Verified**: `True` | **Paired Live Eval**: `2000` shoes (`eval_seed=9001`)

## Primary Metrics: Single-Decision Regret (vs Blackjack 1.1 Oracle)

| Model | Family | Mode | Mean Regret | Median | p95 | 95% Boot CI | Agree (Strict / Noise) | MAE / RMSE | Illegal |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EV Maximizer AI (DP Approx) | `math_dp_approx` | `exact` | 0.0003 | 0.0000 | 0.0000 | [0.0000, 0.0010] | 99.33% / 100.00% | 0.0051 / 0.0145 | 0 |
| Basic Strategy AI | `rule_based` | `exact` | 0.0020 | 0.0000 | 0.0000 | [0.0005, 0.0038] | 95.33% / 96.67% | — / — | 0 |
| SupNN Old Baseline (formal_6d) | `supervised_nn` | `exact` | 0.0382 | 0.0000 | 0.1975 | [0.0209, 0.0588] | 76.67% / 78.67% | 0.1877 / 0.2567 | 0 |
| SupNN A: Baseline (strat_v1) | `supervised_nn` | `exact` | 0.0443 | 0.0000 | 0.2441 | [0.0237, 0.0691] | 77.33% / 80.67% | 0.1266 / 0.1958 | 0 |
| SupNN B: Regret-Weighted | `supervised_nn` | `exact` | 0.0413 | 0.0000 | 0.2140 | [0.0213, 0.0657] | 78.67% / 82.00% | 0.1257 / 0.1853 | 0 |
| SupNN C: EV+Regret Combined | `supervised_nn` | `exact` | 0.0426 | 0.0000 | 0.2326 | [0.0223, 0.0670] | 78.67% / 82.00% | 0.1239 / 0.1853 | 0 |
| DQN A: Old Baseline | `deep_rl` | `exact` | 0.1007 | 0.0000 | 0.5392 | [0.0714, 0.1335] | 60.00% / 62.00% | 0.5118 / 0.7544 | 0 |
| DQN B: Double DQN | `deep_rl` | `exact` | 0.1080 | 0.0000 | 0.5984 | [0.0772, 0.1439] | 61.33% / 63.33% | 0.4705 / 0.6397 | 0 |
| DQN C: Sup-Init + Double DQN | `deep_rl` | `exact` | 0.0545 | 0.0000 | 0.3117 | [0.0352, 0.0766] | 71.33% / 74.67% | 0.3272 / 0.4658 | 0 |
| Tabular Q A: Old v1 (first_legal) | `tabular_rl` | `exact` | 0.1771 | 0.0000 | 0.7811 | [0.1265, 0.2345] | 50.67% / 54.00% | 0.3649 / 0.4664 | 0 |
| Tabular Q B: v1 + Safe Default | `tabular_rl` | `exact` | 0.1126 | 0.0000 | 0.6546 | [0.0764, 0.1546] | 60.67% / 64.67% | 0.3649 / 0.4664 | 0 |
| Tabular Q C: v2 Compact+Split | `tabular_rl` | `exact` | 0.1144 | 0.0000 | 0.5301 | [0.0804, 0.1546] | 58.00% / 60.00% | 0.3249 / 0.4362 | 0 |
| Random AI | `random_baseline` | `exact` | 0.3254 | 0.1396 | 1.5080 | [0.2560, 0.4041] | 33.33% / 36.67% | — / — | 0 |

## Secondary Metrics: Full-Hand Simulated Reward Validation (Paired Shoes)

| Model | Family | Episodes | Avg Reward (±SE) | 95% t-CI | Win% | Latency Mean / p95 (ms) | Illegal Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| EV Maximizer AI (DP Approx) | `math_dp_approx` | 2000 | -0.0540 (±0.0242) | [-0.1014, -0.0066] | 42.31% | 1.383 / 2.445 | 0.00% |
| Basic Strategy AI | `rule_based` | 2000 | -0.0450 (±0.0241) | [-0.0923, +0.0023] | 42.76% | 0.168 / 0.290 | 0.00% |
| SupNN Old Baseline (formal_6d) | `supervised_nn` | 2000 | -0.0455 (±0.0223) | [-0.0892, -0.0018] | 43.74% | 0.277 / 0.563 | 0.00% |
| SupNN A: Baseline (strat_v1) | `supervised_nn` | 2000 | -0.0350 (±0.0241) | [-0.0822, +0.0122] | 43.31% | 0.226 / 0.375 | 0.00% |
| SupNN B: Regret-Weighted | `supervised_nn` | 2000 | -0.0305 (±0.0243) | [-0.0781, +0.0171] | 43.42% | 0.231 / 0.358 | 0.00% |
| SupNN C: EV+Regret Combined | `supervised_nn` | 2000 | -0.0435 (±0.0240) | [-0.0906, +0.0036] | 43.48% | 0.225 / 0.361 | 0.00% |
| DQN A: Old Baseline | `deep_rl` | 2000 | -0.1340 (±0.0242) | [-0.1814, -0.0866] | 40.66% | 0.252 / 0.374 | 0.00% |
| DQN B: Double DQN | `deep_rl` | 2000 | -0.1185 (±0.0236) | [-0.1648, -0.0722] | 40.52% | 0.255 / 0.407 | 0.00% |
| DQN C: Sup-Init + Double DQN | `deep_rl` | 2000 | -0.0935 (±0.0238) | [-0.1402, -0.0468] | 41.98% | 0.239 / 0.355 | 0.00% |
| Tabular Q A: Old v1 (first_legal) | `tabular_rl` | 2000 | -0.1740 (±0.0258) | [-0.2246, -0.1234] | 39.29% | 0.028 / 0.039 | 0.00% |
| Tabular Q B: v1 + Safe Default | `tabular_rl` | 2000 | -0.1520 (±0.0246) | [-0.2002, -0.1038] | 39.71% | 0.032 / 0.050 | 0.00% |
| Tabular Q C: v2 Compact+Split | `tabular_rl` | 2000 | -0.1030 (±0.0231) | [-0.1482, -0.0578] | 41.57% | 0.022 / 0.032 | 0.00% |
| Random AI | `random_baseline` | 2000 | -0.4495 (±0.0280) | [-0.5043, -0.3947] | 31.55% | 0.141 / 0.243 | 0.00% |

## Exact Oracle vs Hybrid Monte Carlo Regret

| Model | Exact n | Exact Mean Regret | Exact Agree | Hybrid/MC n | Hybrid Mean Regret | Hybrid Agree |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| EV Maximizer AI (DP Approx) | 73 | 0.0000 | 100.00% | 77 | 0.0007 | 98.70% |
| Basic Strategy AI | 73 | 0.0007 | 97.26% | 77 | 0.0033 | 93.51% |
| SupNN Old Baseline (formal_6d) | 73 | 0.0415 | 80.82% | 77 | 0.0351 | 72.73% |
| SupNN A: Baseline (strat_v1) | 73 | 0.0428 | 84.93% | 77 | 0.0456 | 70.13% |
| SupNN B: Regret-Weighted | 73 | 0.0406 | 86.30% | 77 | 0.0420 | 71.43% |
| SupNN C: EV+Regret Combined | 73 | 0.0398 | 87.67% | 77 | 0.0453 | 70.13% |
| DQN A: Old Baseline | 73 | 0.0969 | 68.49% | 77 | 0.1043 | 51.95% |
| DQN B: Double DQN | 73 | 0.0831 | 75.34% | 77 | 0.1316 | 48.05% |
| DQN C: Sup-Init + Double DQN | 73 | 0.0350 | 82.19% | 77 | 0.0731 | 61.04% |
| Tabular Q A: Old v1 (first_legal) | 73 | 0.1844 | 61.64% | 77 | 0.1703 | 40.26% |
| Tabular Q B: v1 + Safe Default | 73 | 0.1298 | 71.23% | 77 | 0.0963 | 50.65% |
| Tabular Q C: v2 Compact+Split | 73 | 0.1152 | 67.12% | 77 | 0.1136 | 49.35% |
| Random AI | 73 | 0.4102 | 38.36% | 77 | 0.2450 | 28.57% |

## Paired Difference Tests (Regret per Decision)

| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SupNN A: Baseline (strat_v1) − EV Maximizer AI (DP Approx) | 150 | +0.0439 | 0.0116 | [+0.0211, +0.0668] | [+0.0232, +0.0687] | 0.00021 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Basic Strategy AI | 150 | +0.0423 | 0.0116 | [+0.0193, +0.0652] | [+0.0215, +0.0673] | 0.000372 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − SupNN Old Baseline (formal_6d) | 150 | +0.0061 | 0.0108 | [-0.0152, +0.0273] | [-0.0145, +0.0281] | 0.5739 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − SupNN B: Regret-Weighted | 150 | +0.0030 | 0.0033 | [-0.0036, +0.0096] | [-0.0033, +0.0100] | 0.3707 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − SupNN C: EV+Regret Combined | 150 | +0.0016 | 0.0026 | [-0.0034, +0.0067] | [-0.0029, +0.0065] | 0.5217 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − DQN A: Old Baseline | 150 | -0.0564 | 0.0162 | [-0.0884, -0.0244] | [-0.0884, -0.0248] | 0.000653 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − DQN B: Double DQN | 150 | -0.0637 | 0.0184 | [-0.1001, -0.0274] | [-0.1010, -0.0283] | 0.000697 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − DQN C: Sup-Init + Double DQN | 150 | -0.0103 | 0.0154 | [-0.0407, +0.0202] | [-0.0399, +0.0201] | 0.5068 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − Tabular Q A: Old v1 (first_legal) | 150 | -0.1328 | 0.0301 | [-0.1923, -0.0733] | [-0.1947, -0.0775] | 2e-05 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Tabular Q B: v1 + Safe Default | 150 | -0.0683 | 0.0227 | [-0.1131, -0.0235] | [-0.1149, -0.0250] | 0.00305 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Tabular Q C: v2 Compact+Split | 150 | -0.0701 | 0.0215 | [-0.1125, -0.0277] | [-0.1142, -0.0307] | 0.001348 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Random AI | 150 | -0.2811 | 0.0396 | [-0.3593, -0.2029] | [-0.3617, -0.2076] | 0 | `statistically_distinguishable` |
| Basic Strategy AI − EV Maximizer AI (DP Approx) | 150 | +0.0017 | 0.0008 | [+0.0002, +0.0032] | [+0.0004, +0.0034] | 0.03137 | `statistically_distinguishable` |

## Paired Difference Tests (Reward per Episode)

| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SupNN A: Baseline (strat_v1) − EV Maximizer AI (DP Approx) | 2000 | +0.0190 | 0.0332 | [-0.0461, +0.0841] | [-0.0455, +0.0825] | 0.5674 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − Basic Strategy AI | 2000 | +0.0100 | 0.0335 | [-0.0558, +0.0758] | [-0.0565, +0.0740] | 0.7657 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − SupNN Old Baseline (formal_6d) | 2000 | +0.0105 | 0.0313 | [-0.0509, +0.0719] | [-0.0510, +0.0715] | 0.7376 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − SupNN B: Regret-Weighted | 2000 | -0.0045 | 0.0343 | [-0.0718, +0.0628] | [-0.0730, +0.0625] | 0.8957 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − SupNN C: EV+Regret Combined | 2000 | +0.0085 | 0.0278 | [-0.0461, +0.0631] | [-0.0460, +0.0630] | 0.7602 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − DQN A: Old Baseline | 2000 | +0.0990 | 0.0337 | [+0.0329, +0.1651] | [+0.0330, +0.1630] | 0.003344 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − DQN B: Double DQN | 2000 | +0.0835 | 0.0331 | [+0.0185, +0.1485] | [+0.0180, +0.1490] | 0.01183 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − DQN C: Sup-Init + Double DQN | 2000 | +0.0585 | 0.0339 | [-0.0079, +0.1249] | [-0.0070, +0.1225] | 0.08421 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − Tabular Q A: Old v1 (first_legal) | 2000 | +0.1390 | 0.0348 | [+0.0707, +0.2073] | [+0.0705, +0.2065] | 6.7e-05 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Tabular Q B: v1 + Safe Default | 2000 | +0.1170 | 0.0330 | [+0.0522, +0.1818] | [+0.0520, +0.1820] | 0.000406 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Tabular Q C: v2 Compact+Split | 2000 | +0.0680 | 0.0322 | [+0.0049, +0.1311] | [+0.0065, +0.1315] | 0.03482 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Random AI | 2000 | +0.4145 | 0.0363 | [+0.3434, +0.4856] | [+0.3450, +0.4875] | 0 | `statistically_distinguishable` |
| Basic Strategy AI − EV Maximizer AI (DP Approx) | 2000 | +0.0090 | 0.0332 | [-0.0561, +0.0741] | [-0.0565, +0.0735] | 0.7865 | `insufficient_evidence` |

## Error Concentration Diagnosis

| Model | Concentration Type | Disagreements | Low (<0.02) % of Errors / Regret | High (>=0.10) % of Errors / Regret | Top 10% Error Share |
| :--- | :--- | ---: | ---: | ---: | ---: |
| EV Maximizer AI (DP Approx) | `mixed_moderate_and_high_impact_errors` | 1 | 0.0% / 0.0% | 0.0% / 0.0% | 100.0% |
| Basic Strategy AI | `mixed_moderate_and_high_impact_errors` | 7 | 14.3% / 0.5% | 0.0% / 0.0% | 22.3% |
| SupNN Old Baseline (formal_6d) | `dominated_by_few_high_impact_blunders` | 35 | 8.6% / 0.5% | 48.6% / 84.5% | 45.8% |
| SupNN A: Baseline (strat_v1) | `dominated_by_few_high_impact_blunders` | 34 | 17.6% / 1.2% | 47.1% / 87.5% | 47.5% |
| SupNN B: Regret-Weighted | `dominated_by_few_high_impact_blunders` | 32 | 15.6% / 1.0% | 43.8% / 86.1% | 51.0% |
| SupNN C: EV+Regret Combined | `dominated_by_few_high_impact_blunders` | 32 | 15.6% / 1.0% | 46.9% / 87.3% | 49.4% |
| DQN A: Old Baseline | `dominated_by_few_high_impact_blunders` | 60 | 8.3% / 0.3% | 68.3% / 93.0% | 30.4% |
| DQN B: Double DQN | `dominated_by_few_high_impact_blunders` | 58 | 3.5% / 0.1% | 70.7% / 94.0% | 30.9% |
| DQN C: Sup-Init + Double DQN | `dominated_by_few_high_impact_blunders` | 43 | 7.0% / 0.3% | 55.8% / 87.8% | 34.4% |
| Tabular Q A: Old v1 (first_legal) | `dominated_by_few_high_impact_blunders` | 74 | 4.0% / 0.1% | 70.3% / 95.3% | 40.3% |
| Tabular Q B: v1 + Safe Default | `dominated_by_few_high_impact_blunders` | 59 | 6.8% / 0.3% | 66.1% / 93.6% | 36.8% |
| Tabular Q C: v2 Compact+Split | `dominated_by_few_high_impact_blunders` | 63 | 3.2% / 0.1% | 68.2% / 93.2% | 41.1% |
| Random AI | `dominated_by_few_high_impact_blunders` | 100 | 3.0% / 0.1% | 81.0% / 98.1% | 34.2% |
