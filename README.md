# Blackjack Lab

**Blackjack Lab** 是一個全端 21 點（Blackjack）遊戲與數學機率研究平台，結合 **React 19 + TypeScript** 互動介面與 **Python 3.11+ / FastAPI** 權威遊戲引擎、多人 WebSocket 房間及機率／期望值（EV）模擬服務。

---

## 1. 功能總覽

應用程式提供 **9 個主要頁面**，分為兩大區塊（支援 **繁體中文 / English** 雙語切換與 **淺色 / 深色** 主題）：

### 實戰與規則教學

| 頁面 | 元件 | 功能說明 |
| :--- | :--- | :--- |
| **牌桌實戰** | `GameTableView` | 2.5D 立體牌桌，支援 4 種模式（`solo`、`dual`、`player_vs_ai`、`ai_vs_ai`）、洗牌動畫、明牌／暗牌隱私模式、即時 **Hi-Lo 算牌器**（流水數 RC / 真數 TC）、基本策略訓練（`assist` / `quiz` / `off` 含失誤紀錄與 EV 損失估算）、AI 單步播放與批次模擬（1–500 局），並可切換 S17/H17、牌副數、Peek/No-Peek 與賠率。 |
| **線上多人** | `MultiplayerRoomView` | 最多 **6 位玩家**共用同一位莊家，支援房主選擇擔任 **玩家（`player`）** 或 **莊家（`dealer`）**、6 碼房號加入、WebSocket 權威同步與斷線重連、籌碼餘額（Bankroll）管理、6 款頭像選擇，以及莊家思考與逐張開牌節奏。進入多人房間時會自動鎖定「下一步判斷」工具防止看牌作弊。 |
| **21 點規則** | `RulesGuideView` | 互動式規則教學與手牌點數試算沙盒，說明軟硬牌（Soft/Hard Ace）、S17 / H17 莊家規則、四大操作與賠率。 |

### 策略與機率研究工具

| 頁面 | 元件 | 功能說明 |
| :--- | :--- | :--- |
| **下一步判斷** | `NextMoveAdvisorView` | 輸入手牌、莊家明牌與已移除牌張，立即取得最佳行動建議，並支援模擬抽下一張牌。多人對戰進行中會停用。 |
| **Blackjack 1.1** | `DecisionModelView` | 有限牌組精確組合（Exact Combinatorial）與固定種子蒙地卡羅 EV 分析模型，支援 `1` / `2` / `6` / `8` 副牌與 `known_removed_cards`（API 層透過 Pydantic `extra="forbid"` 禁止傳入莊家暗牌），回傳各行動 EV、勝／和／負／爆牌機率、95% 信賴區間、莊家終盤分佈與結構化解釋。 |
| **基本策略表** | `StrategyMatrixView` | 完整 Hard / Soft / Pair 基本策略決策矩陣，可依 S17 / H17 與 DAS（分牌後加倍）規則動態切換。 |
| **單局期望值分析** | `SpotAnalyzerView` | 針對指定兩張手牌對陣莊家明牌，進行 `Hit` / `Stand` / `Double` / `Split` 條件期望值與莊家結果分佈模擬。 |
| **蒙地卡羅 EV** | `MonteCarloView` | 大規模多局模擬（`100`–`50,000` 局，支援 `1`–`8` 副牌靴與穿透率 `0.2`–`0.95`），涵蓋 `basic_strategy`、`hilo_spread`、`mimic_dealer`、`never_bust` 四種策略，提供收斂曲線、莊家明牌分組統計、最大回撤、破產風險（Risk of Ruin）與凱利公式（Kelly Criterion）分析。 |
| **AI 策略比較** | `AIComparisonView` | 在相同牌靴（Paired Shoes）與規則下公平比較 `Basic Strategy AI`、`EV Maximizer AI`（基於可見牌組成權重的 Markov DP 近似）與 `Random AI`（`50`–`5,000` 局）的平均 EV、勝率與標準差。 |

---

## 2. 技術架構

- **前端**：React 19、TypeScript、Vite 8、Tailwind CSS v4、Recharts、Motion、Lucide React、Web Audio API（`deal` / `win` / `bust` 合成音效）
- **後端**：Python >= 3.11、FastAPI、Pydantic v2、Uvicorn、WebSockets（所有遊戲、AI 代理與研究計算皆於本地 Python 執行，無須外部 LLM API）
- **統一開發與代理層**：`server.ts`（Express）於 Port `3000` 掛載 Vite Middleware（開發）或靜態 `dist/`（正式），自動啟動內部 FastAPI（預設 `127.0.0.1:8765`）並代理 `/api` HTTP 請求與 `/api/*` WebSocket 升級連線。
- **前後端分離部署**：支援透過 `render.yaml` 部署至 Render（FastAPI Web Service + Vite Static Site）。

> **狀態儲存說明**：`GameSessionStore`（最多 200 個牌局）與 `RoomStore`（最多 200 個房間）皆為 **記憶體內（In-Memory）儲存**，因此部署 FastAPI 時請維持單一 Worker（`--workers 1`），重啟服務後進行中的牌局與房間會重置。前端偏好（語言、主題）、頭像紀錄與策略訓練失誤統計則保存於瀏覽器 `localStorage` / `sessionStorage`。

---

## 3. 環境需求

- **Node.js**：`^20.19.0` 或 `>=22.12.0`
- **Python**：`>= 3.11`（`backend/.python-version` 為 `3.11`，`render.yaml` 使用 `3.11.11`）
- **Python 套件**（見 `backend/requirements.txt`）：`fastapi`、`uvicorn`、`websockets`、`pydantic`、`httpx`、`pytest`

---

## 4. 安裝與本機啟動

### 方式一：一鍵啟動前後端（推薦）

1. 安裝前端相依套件：

   ```bash
   npm install
   ```

2. （建議）預先建立後端虛擬環境並安裝 Python 套件：

   ```bash
   python3 -m venv backend/.venv
   backend/.venv/bin/pip install -r backend/requirements.txt
   ```

   > 若未預先安裝且系統 `python3` 缺少必要套件，`server.ts` 啟動時也會嘗試自動建立 `backend/.venv` 並下載安裝相依套件。

3. 啟動統一開發伺服器（同時啟動 Express/Vite 與 FastAPI 代理）：

   ```bash
   npm run dev
   ```

   開啟 `http://localhost:3000` 即可使用。

### 方式二：前後端分開啟動

1. 啟動 FastAPI 後端（預設 `8000` Port，或自行指定）：

   ```bash
   PYTHONPATH=backend uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload --workers 1
   ```

2. 設定前端環境變數並啟動 Vite：

   ```bash
   export VITE_API_BASE_URL=http://localhost:8000
   npx vite --port 5173
   ```

### 其他常用指令

```bash
# 前端 TypeScript 型別檢查
npm run lint

# 建置前端正式版（輸出至 dist/）
npm run build

# 執行後端全部 pytest 測試
pytest -c backend/pyproject.toml backend/tests

# 執行單一測試檔案
pytest -c backend/pyproject.toml backend/tests/test_multiplayer_rooms.py
```

---

## 5. 環境變數設定

可參考專案根目錄的 `.env.example`：

| 變數名稱 | 用途說明 | 預設值 |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | 前端獨立靜態部署時指向 FastAPI 的公開網址（例如 `https://blackjack-lab-api.onrender.com`）。透過 `server.ts` 統一代理時請留空。 | `""` |
| `CORS_ORIGINS` | FastAPI `CORSMiddleware` 允許的前端來源（以逗號分隔）。若未設定會回退讀取 `FRONTEND_URL`。 | `"*"` |
| `FRONTEND_URL` | `CORS_ORIGINS` 未設定時的單一來源備援。 | 未設定 |
| `FASTAPI_PORT` | `server.ts` 在內部啟動 FastAPI 的監聽埠號。 | `8765` |

> `.env.example` 中亦保留 AI Studio 平台範本欄位（`GEMINI_API_KEY`、`APP_URL`），但目前 Blackjack Lab 的遊戲、AI 代理與研究模組皆未依賴外部 Gemini API。

---

## 6. 專案目錄與模組架構

```text
.
├── server.ts                  # Express + Vite + FastAPI HTTP/WS 統一代理入口
├── render.yaml                # Render 前後端分離部署設定
├── backend/
│   ├── pyproject.toml         # pytest 設定
│   ├── requirements.txt       # FastAPI / Pydantic / Uvicorn / WebSockets / pytest
│   ├── app/
│   │   ├── main.py            # FastAPI 應用程式入口（API v2.0.0）與 CORS 設定
│   │   ├── engine/            # 核心遊戲引擎
│   │   │   ├── enums.py       # Suit、Rank、DealMode、GamePhase、PlayerAction、HandOutcome
│   │   │   ├── cards.py       # 不可變 Card、點數屬性與 Hi-Lo 標籤（hilo_value）
│   │   │   ├── deck.py        # 單副 Deck 與多副 Shoe（穿透率與切牌重洗判定）
│   │   │   ├── hand.py        # Hand 多 A 動態點數（Soft/Hard）、Bust、Natural BJ 判定
│   │   │   ├── dealer.py      # Dealer S17/H17 策略、暗牌揭露與 PublicDealerView
│   │   │   ├── game.py        # BlackjackGame 狀態機、結算、viewer_id 隔離與可見牌 Hi-Lo 計數
│   │   │   └── __init__.py    # 引擎公開匯出
│   │   ├── research/          # 機率研究與本地 AI 模組
│   │   │   ├── strategy.py    # 基本策略查表、建議動作與策略矩陣匯出
│   │   │   ├── simulator.py   # 蒙地卡羅 EV 模擬、單局條件分析與 EV 損失估算
│   │   │   ├── decision_model.py # Blackjack 1.1 有限牌組精確組合與種子蒙地卡羅分析
│   │   │   └── ai_agents.py   # Basic Strategy / EV Maximizer / Random AI 與成對基準測試
│   │   └── api/               # REST 與 WebSocket 介面層
│   │       ├── store.py       # GameSessionStore 與常數時間 Bearer Token 驗證
│   │       ├── schemas.py     # Pydantic v2 請求／回應模型
│   │       ├── routes.py      # 牌局、AI 模擬與研究分析 REST 路由
│   │       └── rooms.py       # 多人房間管理（RoomStore）與權威 WebSocket 端點
│   └── tests/                 # 單元與整合測試（11 個測試模組）
├── src/
│   ├── App.tsx                # 導覽抽屜、手機底部列與分頁路由殼層
│   ├── api/client.ts          # REST 與 WebSocket API 用戶端
│   ├── contexts/              # PreferencesContext（繁中/EN 語言、淺色/深色主題）
│   ├── i18n/                  # translations.ts、rulesTranslations.ts
│   ├── constants/avatars.ts   # 6 款頭像定義與 FNV-1a 名稱雜湊預設配對
│   ├── types/blackjack.ts     # 前端共用 TypeScript 型別
│   ├── utils/sound.ts         # Web Audio 合成音效
│   └── components/            # 9 大頁面元件與共用 UI（牌面、牌堆、洗牌動畫、頭像、聚光燈）
└── docs/
    └── architecture.md        # 核心引擎（M1 階段）設計與資料隱私隔離參考文件
```

### 測試模組清單（`backend/tests/`）

- 核心引擎：`test_cards.py`、`test_deck.py`、`test_hand.py`、`test_dealer.py`、`test_game.py`
- 研究與 API：`test_research_and_api.py`、`test_decision_model_v1_1.py`、`test_ai_and_arena.py`
- 多人房間與回歸驗證：`test_multiplayer_rooms.py`、`test_new_features.py`、`test_audit_regressions.py`

---

## 7. API 與 WebSocket 端點

### 健康檢查與單機／AI 牌局

| 方法 | 路徑 | 驗證 | 說明 |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | 無 | 服務健康檢查（另提供 `GET /` 簡易狀態回應） |
| `POST` | `/api/games` | 無 | 建立新牌局（支援人類與內建 AI 座位），回傳 `game_id` 與各座位 `seat_tokens` |
| `GET` | `/api/games/{game_id}` | 選填 Bearer | 取得公開狀態；若附帶 `viewer_id` 查詢參數則必須提供對應座位 Bearer Token |
| `POST` | `/api/games/{game_id}/round` | Bearer | 在既有牌桌開始新局 |
| `POST` | `/api/games/{game_id}/actions` | Bearer | 執行當前行動座位的操作（`hit` / `stand` / `double_down` / `split`），並回傳基本策略回饋 |
| `POST` | `/api/games/{game_id}/ai-step` | Bearer | 由目前輪到的 AI 座位依公開資訊執行單步決策 |
| `POST` | `/api/games/{game_id}/ai-simulate` | Bearer | 僅限全 AI 座位牌桌，批次快速模擬多局並回傳座位統計 |

### 多人即時房間

| 方法 / 協定 | 路徑 | 驗證 | 說明 |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/rooms` | 無 | 建立多人房間（可指定房主角色為 `player` 或 `dealer`） |
| `POST` | `/api/rooms/{room_code}/join` | 無 | 以玩家身分加入房間（上限 6 位玩家，回合進行中禁止加入） |
| `GET` | `/api/rooms/{room_code}` | 選填 Bearer | 取得房間快照（帶 Token 時回傳個人化視角） |
| `WebSocket` | `/api/rooms/{room_code}/ws?token=<player_token>` | Query Token | 權威即時同步連線 |

**WebSocket 用戶端訊息（`type`）**：
`ping` / `sync`、`set_avatar`、`set_bet`、`reset_bankroll`、`start_game` / `start_round`（房主）、`reset_shoe`（房主）、`player_action`、`leave_room`。

**WebSocket 伺服器訊息**：
- `room_state`（含 `event`：`player_joined`、`player_connected`、`player_reconnected`、`player_disconnected`、`player_left`、`avatar_updated`、`bet_updated`、`bankroll_reset`、`round_started`、`action_performed`、`dealer_thinking`、`dealer_step`、`round_settled`、`shoe_reset`、`sync`）
- `error`（含錯誤代碼 `code` 與說明 `message`）

### 策略與研究分析

| 方法 | 路徑 | 說明 |
| :--- | :--- | :--- |
| `GET` | `/api/research/strategy-matrix` | 依 `stand_on_soft_17` 與 `allow_double_after_split` 匯出完整基本策略表 |
| `POST` | `/api/research/strategy-advice` | 查詢自訂手牌與莊家明牌之基本策略建議 |
| `POST` | `/api/research/simulate` | 執行蒙地卡羅 EV、破產風險與凱利公式模擬 |
| `POST` | `/api/research/analyze-spot` | 單局指定手牌條件機率與各行動 EV 分析 |
| `POST` | `/api/research/compare-ai` | 相同牌靴成對比較三種本地 AI 策略 |
| `POST` | `/api/v1/decision/analyze` | Blackjack 1.1 精確組合與蒙地卡羅 EV 分析（別名：`/api/research/decision-analyze`） |

---

## 8. 遊戲規則摘要與實作範圍

- **牌組**：支援單副 52 張 `Deck` 與多副（1–8 副）`Shoe`（含穿透率 `penetration` 與自動重洗選項）。
- **點數計算**：`2`–`10` 依牌面，`J`/`Q`/`K` 計 `10`，`A` 動態計為 `1` 或 `11`（支援任意多張 A）。
- **莊家規則**：可設定 **S17**（Soft 17 停牌，預設）或 **H17**（Soft 17 要牌），並支援 `dealer_peek_for_blackjack`（預設開啟）。
- **玩家操作**：`Hit`（要牌）、`Stand`（停牌）、`Double Down`（加倍下注，支援切換是否允許分牌後加倍 DAS）、`Split`（分牌，預設依等值牌可分，可調整 `split_by_value`；分牌 A 僅補一張牌即結束；不允許 Resplit）。
- **賠付比例**：預設 Natural Blackjack `3:2`（`blackjack_payout_ratio=1.5`，API 支援 `1.0`–`2.0`）、一般勝利 `1:1`、平手 `Push` 退回注碼。
- **隱私隔離**：所有 API 與 WebSocket 皆透過 `viewer_id` 與 Bearer / Query Capability Token 隔離，被遮罩的暗牌只輸出 `{"hidden": true}`，不會洩漏 `rank`、`suit` 或推導點數；Hi-Lo 流水數／真數亦嚴格依該視角可見牌張計算。
- **操作快捷鍵**（單人／AI 牌桌）：`H` 要牌、`S` 停牌、`D` 加倍、`P` 分牌、`Space` 下一局。

### 目前已知限制

1. 尚未實作 Surrender（投降）、Insurance（保險）、Even Money 與連續分牌（Resplit，`allow_resplit` 於 API 層固定為 `False`）。
2. 單人／AI 牌桌 API（`/api/games`）僅計算單局損益，未內建帳戶餘額扣款；籌碼餘額（Bankroll）扣款與重置功能僅在 **線上多人房間（`/api/rooms`）** 實作。
3. 所有後端牌局與多人房間資料皆保存於記憶體，尚無持久化資料庫與使用者帳號系統。
4. `docs/architecture.md` 仍為早期核心引擎（M1）設計文件，後續研究層與多人即時架構請以上述目錄與程式碼為準。
