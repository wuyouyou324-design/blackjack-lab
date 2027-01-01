# Blackjack Lab M1 — 系統架構文件

## 1. 架構目標與設計原則

M1 核心引擎的設計目標為：

- **高內聚、低耦合**：將牌面、牌組、計分規則、莊家策略與回合狀態機切分為獨立模組，維持單向依賴（DAG），避免單一巨型類別。
- **完全確定性與可測試性**：支援依賴注入 `random.Random` 與指定牌序的 `Deck`，讓單元測試與未來研究模擬可 100% 重現。
- **嚴格資料隱私邊界**：內部領域物件（真實 `Card`、`Hand`、`Dealer`）與對外公開投影（`PublicGameState`、`PublicDealerView`、`PublicHandView`、`CardView`）完全分離，確保暗牌在資料層即被遮罩。
- **規則參數化**：透過 `GameConfig` 封裝可變規則（如 `stand_on_soft_17`、`deal_mode`、`blackjack_payout_ratio`、`allow_resplit`、`dealer_peek_for_blackjack`），為 M2 數學研究變體對照預留擴充點。

---

## 2. 模組依賴關係

```text
                       ┌──────────────┐
                       │   enums.py   │
                       └──────┬───────┘
                              │
                              ▼
                       ┌──────────────┐
                       │   cards.py   │
                       └──────┬───────┘
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
       ┌──────────────┐                ┌──────────────┐
       │   deck.py    │                │   hand.py    │
       └──────┬───────┘                └──────┬───────┘
              │                               │
              └───────────────┬───────────────┘
                              ▼
                       ┌──────────────┐
                       │  dealer.py   │
                       └──────┬───────┘
                              │
                              ▼
                       ┌──────────────┐
                       │   game.py    │
                       └──────┬───────┘
                              │
                              ▼
                       ┌──────────────┐
                       │ __init__.py  │
                       └──────────────┘
```

### 依賴規則說明
1. `enums.py` 無任何內部依賴，提供全域列舉型別。
2. `cards.py` 僅依賴 `enums.py`，定義不可變值物件 `Card`。
3. `deck.py` 與 `hand.py` 彼此獨立，皆僅依賴 `cards.py` 與 `enums.py`。
4. `dealer.py` 組合 `Hand` 與 `Deck`，負責莊家自動補牌邏輯及莊家公開視圖投影。
5. `game.py` 協調 `_PlayerSeat`、`Dealer` 與 `Deck`，掌控回合狀態機與各視角的公開狀態投影。

---

## 3. 資料流向與狀態轉換

### 3.1 回合生命週期（GamePhase）

```text
  NOT_STARTED ──start_round()──▶ PLAYER_TURN ──所有手牌完成──▶ DEALER_TURN ──結算──▶ SETTLED
       ▲                             │                                                │
       │                             └─(莊家 Peek 命中 Natural BJ 或全員天牌)──────────┘
       └───────────────────────────start_round() (下一局)─────────────────────────────┘
```

1. **開局發牌（`start_round`）**：
   - 驗證下注額（`> 0`）與牌組剩餘張數足夠（`2 * (玩家數 + 1)`）。
   - 依序發給每位玩家與莊家各兩張牌。
   - 若啟用 `dealer_peek_for_blackjack` 且莊家明牌為 `A` 或 `10` 點牌，立即檢查莊家是否為 Natural Blackjack；若為真則翻開莊家暗牌並直接結算。
2. **玩家回合（`PLAYER_TURN`）**：
   - `BlackjackGame` 維護游標 `(active_player_idx, active_hand_idx)`，確保依座位與手牌順序執行操作。
   - **Hit**：從 `Deck` 抽一張牌加入 `Hand`；若爆牌或達 21 點則自動推進游標。
   - **Stand**：標記手牌為 `is_stood=True` 並推進游標。
   - **Double Down**：先驗證僅 2 張牌且符合分牌後加倍規則，抽 1 張牌成功後將下注加倍、加入手牌並標記 `is_doubled=True`（立即完成該手牌並推進）。
   - **Split**：驗證兩張初始牌可分牌且非二次分牌，確認 `Deck` 至少剩 2 張後拆分為兩手獨立 `Hand` 各自補 1 張牌；若為分牌 A，兩手立即標記 `is_split_aces=True`（即刻完成不可再操作）。
3. **莊家回合與結算（`DEALER_TURN` → `SETTLED`）**：
   - 僅當所有玩家的所有手牌皆處於完成狀態（Stand / Double / Split A / Bust / 21）才進入莊家回合。
   - 若場上仍有未爆牌且非 Natural Blackjack 的活手牌，`Dealer.play_turn(deck)` 會翻開暗牌並持續補牌至點數 `>= 17`（對 Soft 17 停牌）或爆牌。
   - 若所有玩家手牌皆已爆牌或全為 Natural Blackjack，莊家僅翻開暗牌不需額外補牌，隨即進行全場結算。

---

## 4. 明牌與暗牌隱私隔離架構

為滿足「資料與公開資訊完全分離」與「未來 API 不得回傳未授權牌面」之要求，引擎在 `game.py` 與 `dealer.py` 採用 **視圖投影（View Projection）** 模式：

```text
內部真實狀態 (Private Domain State)
  ├── _seats[i].hands[j]._cards: list[Card]   (完整真實牌面)
  └── _dealer._hand._cards: list[Card]        (含暗牌)
           │
           ▼  get_public_state(viewer_id)
公開唯讀投影 (PublicGameState)
  ├── DealMode.FACE_UP:
  │     ├── 玩家手牌 ──▶ CardView(hidden=False, rank=..., suit=...)
  │     └── 莊家暗牌 ──▶ 未揭露時 CardView(hidden=True, rank=None, suit=None)
  └── DealMode.FACE_DOWN:
        ├── viewer_id == player_id ──▶ 露出該玩家 CardView 與 total
        ├── viewer_id != player_id ──▶ 強制遮罩 CardView(hidden=True, rank=None, suit=None) 與 total=None
        └── 莊家暗牌               ──▶ 未揭露時強制遮罩
```

- 任何被隱藏的牌在 `CardView` 物件與 `to_dict()` JSON 輸出中，**僅包含 `{"hidden": True}`**，完全不包含 `rank`、`suit` 或推導點數（`total`、`is_soft`、`is_natural_blackjack` 均為 `None`）。
- 即使未來在 M2 加上 FastAPI 層，Route Handler 只需要將驗證後的使用者身分傳入 `game.get_public_state(viewer_id=current_user_id)` 並回傳 `PublicGameState`，即可從架構根本杜絕暗牌洩漏。

---

## 5. Model Lab（模型研究中心）

ML 研究產物之唯讀檢視架構、API 端點、安全防護（Allowlist、Path Confinement、`weights_only=True`）與前端模組說明請參閱 [`docs/model_lab.md`](./model_lab.md)。

