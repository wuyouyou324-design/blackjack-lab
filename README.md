# Blackjack Lab (M1: Core Engine)

## 1. 專案介紹

**Blackjack Lab** 是一個結合 21 點（Blackjack）遊戲與數學機率研究的教育平台，預計分為兩大模式：

1. **遊戲模式（Game Mode）**：讓使用者與電腦莊家進行符合標準規則的 21 點對局。
2. **研究模式（Research Mode）**：提供條件機率、期望值（EV）、基本策略分析與蒙地卡羅模擬等數學研究工具。

目前完成的 **M1 階段**為純 Python 實作的 **Core Engine（核心引擎）**，專注於規則正確性、狀態機嚴謹度、明/暗牌資料隔離與高可測試性，尚未包含 Web API、資料庫或前端介面。

---

## 2. Python 版本需求

- **Python >= 3.11**（已於 Python 3.11.2 驗證通過）
- 執行期僅依賴 **Python 標準函式庫**（`dataclasses`、`enum`、`collections`、`random`）。
- 測試工具：`pytest >= 7.2`。

---

## 3. 安裝方式

於專案根目錄確認 Python 版本並安裝 `pytest`（若環境尚未安裝）：

```bash
python3 --version
pip install pytest
```

若使用 Debian/Ubuntu 系統套件安裝：

```bash
sudo apt-get update && sudo apt-get install -y python3-pytest
```

---

## 4. 如何執行程式

可直接透過 Python 匯入核心引擎並執行單局模擬（可於專案根目錄執行）：

```bash
PYTHONPATH=backend python3 -c "
import random
from app.engine import BlackjackGame, DealMode, Deck, GameConfig

deck = Deck(rng=random.Random(42), auto_shuffle=True)
game = BlackjackGame(
    player_ids=['alice'],
    deck=deck,
    config=GameConfig(deal_mode=DealMode.FACE_UP),
)
game.start_round(100.0)
print('Initial state:', game.get_public_state(viewer_id='alice').to_dict())
game.stand(player_id='alice')
print('Settled state:', game.get_public_state(viewer_id='alice').to_dict())
"
```

---

## 5. 如何執行 pytest

從專案根目錄執行：

```bash
pytest -c backend/pyproject.toml backend/tests
```

或切換至 `backend/` 目錄後直接執行：

```bash
pytest
```

執行特定測試模組：

```bash
pytest -c backend/pyproject.toml backend/tests/test_hand.py
```

---

## 6. 模組架構說明

核心引擎位於 `backend/app/engine/`，各模組職責單一且無循環依賴：

| 模組 | 職責說明 |
| :--- | :--- |
| `enums.py` | 定義 `Suit`、`Rank`、`DealMode`、`GamePhase`、`PlayerAction`、`HandOutcome` 等領域列舉 |
| `cards.py` | 不可變 `Card` 資料類別與基礎點數、花色及序列化方法 |
| `deck.py` | 52 張標準撲克牌建立、`random.Random` 注入洗牌、可控測試牌序、抽牌與空牌組錯誤處理 |
| `hand.py` | `Hand` 手牌管理、通用多 A 動態點數（Soft/Hard）、Bust 與 Natural Blackjack 判定 |
| `dealer.py` | `Dealer` 自動補牌策略（S17）、暗牌揭露控制與公開檢視投影（`PublicDealerView`） |
| `game.py` | `BlackjackGame` 狀態機、玩家操作驗證、結算賠付，以及依 `viewer_id` 隔離隱私的 `PublicGameState` |
| `__init__.py` | 統一匯出公開類別、列舉與領域例外 |

詳細依賴與資料流請參閱 [`docs/architecture.md`](docs/architecture.md)。

---

## 7. Blackjack v1.0 規則

- **牌組**：單副 52 張標準撲克牌（4 花色 × 13 點數，無 Joker），抽完即拋出 `EmptyDeckError`，不自動補牌。
- **點數計算**：
  - `2`–`10` 依牌面點數計算；`J`、`Q`、`K` 計為 `10` 點。
  - `A` 依整手牌動態計為 `1` 或 `11`（支援任意多張 A，例如 `A+7=Soft 18`、`A+7+9=Hard 17`、`A+A=Soft 12`、`A+6+9=Hard 16`；而 `A+A+9` 因其中一張 A 計為 11，總點數為 `21`）。
- **莊家規則**：初始發一張明牌與一張暗牌；總點數 `<= 16` 必須要牌，Hard 17 與 Soft 17 皆須停牌（Stand on Soft 17），爆牌立即結束。
- **玩家操作**：
  - `Hit`：要牌。
  - `Stand`：停牌，結束該手牌行動。
  - `Double Down`：僅限初始兩張牌（含非 A 分牌後兩張牌）；下注額加倍，僅再抽一張牌並立即結束該手牌。
  - `Split`：僅限初始兩張等值牌（預設同點數可分，可透過 `GameConfig.split_by_value` 調整）；不允許 Resplit；分牌後的 A 僅取得一張額外牌即結束，且分牌後組成的 `A + 10 點牌` 計為一般 21 點（非 Natural Blackjack）。
- **賠付與結算**：
  - Natural Blackjack（未分牌之初始 2 張牌為 `A + 10 點牌`）：`3:2`（總返還 `2.5 × bet`）。
  - 一般勝利（Win）：`1:1`（總返還 `2 × bet`）。
  - 平手（Push，含雙方同為 Natural Blackjack）：退還原始下注（總返還 `1 × bet`）。
  - 輸牌（Loss）或爆牌（Bust）：失去該手下注（總返還 `0`）。
- **明/暗牌模式**：
  - `Face-up Mode`：玩家手牌公開，莊家保留一張暗牌直到結算或莊家回合揭露。
  - `Face-down Mode`：玩家僅可透過 `get_public_state(viewer_id=...)` 查看自己的手牌，其他玩家與匿名檢視者僅取得遮罩卡片（`hidden=True`），不會獲得任何牌面資訊。

---

## 8. 已知限制

1. 目前僅實作單副牌（Single-deck）機制，尚未支援多副牌 Shoe 與 Cut Card 重新洗牌。
2. 尚未包含玩家籌碼餘額（Bankroll）帳戶扣款與餘額檢查，僅計算單局每手牌的 `bet`、`payout` 與 `net_profit`。
3. 尚未實作 Surrender（投降）、Insurance（保險）及 Even Money 等進階賭場選項。
4. 目前為純本地引擎模組，尚未透過 FastAPI 暴露 REST API 與 WebSocket/SSE 連線。
5. 說明筆記：`A + A + 9` 在數學定義上為 `11 + 1 + 9 = 21`（含一張計為 11 的 A，故 `is_soft` 為 `True`）；若需將所有 A 計為 1 的 Hard 21，則為如 `A + 10 + 10` 或 `A + A + 9 + 10`。

---

## 9. 未來 M2 開發方向

1. **FastAPI + Pydantic 後端服務層**：將 `PublicGameState` 直接映射為 Pydantic Response Schema，透過 `viewer_id` 驗證確保 API 絕不回傳未授權暗牌。
2. **研究模式核心（Research Engine）**：
   - 支援多副牌 Shoe（`num_decks`）與穿透率設定（Deck Penetration）。
   - 實作蒙地卡羅模擬器（Monte Carlo Simulator）與基本策略（Basic Strategy）EV / 條件機率計算引擎。
   - 透過 `GameConfig` 擴充 H17 / DAS / Resplit / 6:5 賠率等規則變體對照實驗。
3. **前端整合（Vite + React + TypeScript + Tailwind CSS + Recharts）**：打造遊戲互動桌面與機率分佈視覺化儀表板。
