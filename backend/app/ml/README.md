# Blackjack Lab — ML Research Platform (`app.ml`, Phases 2–5)

模組化機器學習研究平台，重用既有 `BlackjackGame` 核心規則與 **Blackjack 1.1** 數學決策模型，並與 FastAPI 線上服務／`backend/requirements.txt` 嚴格隔離。

---

## 模組結構

| 模組 | 階段 | 職責 |
| :--- | :--- | :--- |
| `types.py`, `seeds.py`, `rewards.py`, `observations.py`, `state_encoder.py`, `env.py`, `batch_env.py`, `validation.py` | Phase 2 | 純標準庫模擬環境（`BlackjackEnv`）、41 維正規化特徵向量（`features_v1.0`）、離散 `TabularStateKey`（`tabular_v1.0`）、資訊隔離與伸縮差額報酬。 |
| `oracle_agent.py` | Phase 3 | **Blackjack 1.1** 數學參考 Oracle 轉接器（`math_oracle`），嚴格只讀公開觀測、處理 Split 遮罩與非 Natural 21 1:1 結算。 |
| `dataset.py` | Phase 3 | 離線資料集產生器，採 SHA-256 零洩漏 **Group Split**（`train` / `val` / `test` / `unseen`），保存 `method`、`std_error_per_unit` 與 `simulation_count`。 |
| `supervised/` | Phase 3 | `BlackjackSupervisedNet`（`dual` / `ev_regression` / `classification`）、合法行動遮罩、Early Stopping、Best Checkpoint 與 `history.json`。 |
| `rl/` | Phase 4 | 明確分離 **Tabular Q-Learning**（`tabular_rl`）與 **DQN**（`deep_rl`，含 `ReplayBuffer`、`Target Network`、雙重遮罩、選配 Double DQN 與定期 checkpoint）。 |
| `evaluation.py` | Phase 5 | 統一公平評估競技場（paired shoes、相同規則與資訊限制），輸出 Avg Reward、SE、95% CI、Oracle Agreement、MAE、Regret、訓練時間、推論延遲與非法行動數。 |
| `registry.py` | Phase 5 | 輕量 JSON 實驗與模型註冊表（`ml_artifacts/registry.json`）。 |
| `experiments.py` | Phase 5 | 支援多 seed 重複實驗與 2 CPU / 4 GiB RAM 資源上限的離線正式實驗 CLI。 |

---

## 離線正式實驗指令（2 CPU / 4GB RAM 安全預設）

所有訓練皆為離線執行，**不會**阻塞 FastAPI：

```bash
# 1. 產生零洩漏 Blackjack 1.1 資料集（可先以 2000-4000 筆開始）
PYTHONPATH=backend backend/.venv/bin/python -m app.ml.experiments dataset \
  --samples 4000 --num-decks 6 --num-simulations 1000 --seed 2026 \
  --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 \
  --output-dir ml_artifacts/datasets/formal_6d

# 2. 監督式神經網路多 seed 訓練（Early Stopping + Best Checkpoint + history.json）
PYTHONPATH=backend backend/.venv/bin/python -m app.ml.experiments supervised \
  --dataset-dir ml_artifacts/datasets/formal_6d \
  --seeds 2026 2027 2028 --epochs 60 --patience 12 --num-threads 2 \
  --output-dir ml_artifacts/models/supervised

# 3. Tabular Q-Learning 多 seed 訓練（含定期 checkpoint 與中期評估）
PYTHONPATH=backend backend/.venv/bin/python -m app.ml.experiments tabular-q \
  --num-decks 6 --seeds 2026 2027 2028 --episodes 30000 \
  --checkpoint-interval 10000 --eval-interval 10000 --eval-episodes 2000 \
  --output-dir ml_artifacts/models/tabular_q

# 4. DQN 多 seed 訓練（Replay Buffer + Target Network + 定期 checkpoint）
PYTHONPATH=backend backend/.venv/bin/python -m app.ml.experiments dqn \
  --num-decks 6 --seeds 2026 2027 2028 --episodes 10000 \
  --replay-capacity 20000 --target-update-freq 200 --num-threads 2 \
  --checkpoint-interval 5000 --eval-interval 5000 --eval-episodes 2000 \
  --output-dir ml_artifacts/models/dqn

# 5. 統一公平評估（配對牌靴 + 保留測試集）
PYTHONPATH=backend backend/.venv/bin/python -m app.ml.experiments evaluate \
  --num-decks 6 --eval-episodes 2000 --eval-seed 9001 \
  --dataset-dir ml_artifacts/datasets/formal_6d --dataset-split test \
  --supervised-ckpt ml_artifacts/models/supervised/seed_2026/model.pt \
  --tabular-q-ckpt ml_artifacts/models/tabular_q/seed_2026/tabular_q.json \
  --dqn-dir ml_artifacts/models/dqn/seed_2026 \
  --output-dir ml_artifacts/evaluations/formal_seed2026

# 6. 檢視已註冊模型紀錄
PYTHONPATH=backend backend/.venv/bin/python -m app.ml.experiments list
```

---

## 資訊隔離與模型分類原則

1. **嚴格資訊隔離**：`EnvObservation`、`StateEncoder`、`Blackjack11Oracle` 與所有 ML 模型僅存取 `PublicGameState` 與已結算公開歷史，絕不讀取莊家暗牌或未來牌序。
2. **誠實標註模型類別**：`random_baseline`、`rule_based`、`math_dp_approx`、`math_oracle` 為非 ML 參考模型；`supervised_nn`、`tabular_rl`、`deep_rl` 為機器學習模型，且 Tabular Q-Learning 與 DQN 明確分離。
3. **Tabular 限制**：`TabularStateKey` 為有損壓縮，不嚴格符合有限牌組 Blackjack 的 Markov Property，不同規則設定必須分開訓練與保存。
