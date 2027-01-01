# Model Lab（模型研究中心）技術文件

## 1. 模組總覽

Model Lab 是 Blackjack Lab 的唯讀 ML 研究檢視中心，直接從 `ml_artifacts/` 讀取真實登錄之模型產物、權重檢查點、資料集 Metadata 與評估報告，不修改任何既有遊戲引擎邏輯、規則或研究產物。

## 2. 後端架構（Read-Only API）

實作位置：`backend/app/api/model_lab.py`（掛載於 `backend/app/main.py`）

| Endpoint | 說明 |
| --- | --- |
| `GET /api/model-lab/overview` | 動態統計 Registry 產物數、家族數、訓練版本數、可用/缺漏檢查點數、資料集數、評估報告數，以及最近訓練實驗與最近評估結果 |
| `GET /api/model-lab/models` | 支援 `family`、`version`、`seed`、`search`、`include_reference` 篩選與分頁（`page` / `page_size`） |
| `GET /api/model-lab/models/{model_id}` | 單一模型完整資訊：架構定義、層級參數量、訓練配置、訓練曲線、關聯資料集與評估結果 |
| `GET /api/model-lab/models/{model_id}/parameters` | 真實檢查點權重統計（支援 DQN `network=online|target`），或 Tabular Q 獨立離散狀態表統計；參考基準回傳 `not_applicable` |
| `GET /api/model-lab/checkpoints` | 全部索引檢查點（Best / Latest / Experiment）清單、大小、狀態、建立時間與分頁 |
| `GET /api/model-lab/checkpoints/{checkpoint_id}` | 單一檢查點唯讀檢查報告（Metadata 與快取統計摘要） |
| `GET /api/model-lab/evaluations` | 列出 `ml_artifacts/evaluations/` 中所有可用評估套件 |
| `GET /api/model-lab/compare` | 同套件模型性能比較，並提供可選 `secondary_suite_id` 跨套件條件差異與公平性警示 |

### 安全與效能保障

- **完全唯讀**：僅開放 `GET` 端點，禁止修改、刪除或覆寫任何 Checkpoint。
- **Allowlist ID 驗證**：所有 `model_id`、`checkpoint_id`、`suite_id` 須通過 `_SAFE_ID_RE` 驗證，禁止 `..`、斜線或特殊字元。
- **Path Traversal 防護**：所有檔案解析皆經 `Path.resolve()` 與 `is_relative_to(artifacts_root)` 限制在 `ml_artifacts/` 內。
- **安全反序列化**：PyTorch `.pt` 權重檔皆以 `torch.load(..., map_location="cpu", weights_only=True)` 載入。
- **不暴露二進位與 OS 路徑**：僅回傳 JSON 統計摘要，透過 `_strip_paths_recursive()` 過濾 `/app/...`、`/tmp/...` 等伺服器路徑。
- **快取機制**：昂貴的 Tensor / Tabular Q 統計結果依檔案 `(mtime_ns, size)` 進行執行緒安全記憶體快取。
- **損毀與缺失容錯**：明確回傳 `status: "missing"` 或 `"corrupted"`，不洩漏堆疊追蹤。

## 3. 前端架構

- 型別定義：`src/types/modelLab.ts`
- API Client：`src/api/modelLab.ts`（沿用 `buildApiUrl` 與 `ApiError`）
- 多語系文案：`src/i18n/modelLabTranslations.ts`（`zh-TW` / `en`）
- 格式化工具：`src/utils/modelLabFormat.ts`
- UI 元件（位於 `src/components/modelLab/`）：
  - `ModelLabView.tsx`：主視圖、動態 KPI、最近訓練/評估摘要、6 大子分頁
  - `ModelExplorerPanel.tsx`：篩選、搜尋、分頁瀏覽
  - `ArchitectureExplorerPanel.tsx`：Supervised MLP / DQN / Tabular Q / 數學與規則參考模型架構
  - `ParametersWeightsPanel.tsx`：Neural Tensor 統計（可展開）與獨立 Tabular Q-table 統計
  - `TrainingConfigPanel.tsx`：真實紀錄超參數（缺漏標示為 `未提供` / `Not provided`）、關聯資料集與訓練曲線
  - `CheckpointManagerPanel.tsx`：唯讀檢查點清單與檢查報告
  - `PerformanceDashboardPanel.tsx`：多模型比較、95% Bootstrap CI、Exact vs Hybrid、延遲與公平性檢核

沿用 Blackjack Lab 既有 Pine / Ivory / Gold 設計系統與 Dark / Light Theme，並使用既有 `recharts` 與 `lucide-react`，無新增額外 npm 依賴。

## 4. 已知限制與未提供 Metadata

- **Tabular Q 全域未訪問狀態數**：受限於外部規則與動態牌組組合，僅能紀錄「已訪問狀態數」與「Unseen 評估集中 0 次訪問狀態數」，無法給出全域可達總數。
- **部分 improvement 實驗缺少逐輪曲線**：若該次訓練產物僅保留 `best.meta.json` 而未保存完整 `train_log`，介面會明確提示無逐輪紀錄。
- **部分評估報告缺乏 live reward validation**：例如部分 `stratified_v1_test` 與 `formal_6d_test` 評估報告，會在比較介面明確標示差異。
- **規則與隨機基準模型無 EV 誤差指標**：`Basic Strategy AI` 與 `Random AI` 不輸出 EV 估計值，故 `MAE / RMSE` 顯示為不適用（`—`）。
- **快取為行程內快取**：後端重啟後第一次檢視權重統計會重新計算並再次寫入快取。
