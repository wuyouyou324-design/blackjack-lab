export const rulesTranslations = {
  'zh-TW': {
    heroTitle: '21 點（Blackjack）完整規則指南',
    heroSubtitle:
      '從牌面點數計算、發牌與莊家補牌機制，到四種玩家決策、賠付比例與實驗室進階規則變體，一次掌握 21 點核心數學邏輯。',
    quickActionPlay: '立即到牌桌實戰',
    quickActionMatrix: '查看基本策略表',
    sandbox: {
      title: '互動手牌點數試算器',
      subtitle: '點擊下方牌面或預設組合，即時觀察 A（1 / 11）動態計點、軟牌與硬牌轉換邏輯。',
      presetsLabel: '經典牌型範例',
      presets: [
        { label: 'A + 7（軟 18）', cards: ['A', '7'] },
        { label: 'A + 7 + 9（轉硬 17）', cards: ['A', '7', '9'] },
        { label: 'A + A + 9（軟 21）', cards: ['A', 'A', '9'] },
        { label: 'A + K（天牌 21）', cards: ['A', 'K'] },
        { label: '10 + 6 + 8（爆牌 24）', cards: ['10', '6', '8'] },
      ],
      addCardLabel: '加入一張牌測試點數變化：',
      clearBtn: '清空',
      emptyHint: '請點選至少一張牌來計算點數',
      statusSoft: '軟牌（Soft Hand）· 含 1 張計為 11 的 A，再要牌不會直接爆牌',
      statusHard: '硬牌（Hard Hand）· 無可計為 11 的 A，點數超過 21 即爆牌',
      statusNaturalBj: '天牌 21 點（Natural Blackjack）· 首兩張即達 21 點，預設 3:2 賠付',
      statusBust: '爆牌（Bust）· 總點數超過 21 點，本手立刻判負',
      status21: '一般 21 點 · 三張以上組成 21 點，賠率為 1:1',
      totalLabel: '總點數',
      cardValuesTitle: '牌面點數對照',
      cardValues: [
        { rank: '2 – 10', value: '依牌面數字計算（2 至 10 點）' },
        { rank: 'J / Q / K', value: '一律計為 10 點' },
        { rank: 'A（Ace）', value: '動態計為 11 或 1 點，自動取不超過 21 點的最大值' },
      ],
    },
    flow: {
      title: '單局進行流程',
      steps: [
        {
          step: '01',
          title: '下注與發牌',
          desc: '玩家先設定本局注碼，接著莊家依序發給每位玩家 2 張牌，以及莊家自己 1 張明牌與 1 張暗牌（Hole Card）。',
        },
        {
          step: '02',
          title: '天牌檢查（Dealer Peek）',
          desc: '若玩家首兩張即為 A + 10 點牌，稱為 Natural Blackjack。啟用 Peek 時，若莊家明牌為 A 或 10 點牌，會先偷看暗牌確認是否同為天牌。',
        },
        {
          step: '03',
          title: '玩家輪流決策',
          desc: '若未直接結算，依座位順序由玩家選擇要牌、停牌、加倍或分牌，直到停牌或爆牌（超過 21 點）為止。',
        },
        {
          step: '04',
          title: '莊家補牌與結算',
          desc: '所有未爆牌玩家完成行動後，莊家掀開暗牌並依固定規則補牌（≤16 必拿、≥17 停牌），最後逐手比對點數結算。',
        },
      ],
      dealerRuleTitle: '莊家軟 17 規則差異互動對照',
      s17Label: 'S17（軟 17 停牌）',
      h17Label: 'H17（軟 17 要牌）',
      s17Desc: '莊家拿到 A + 6（軟 17）時必須停牌，不再補牌。此規則對玩家較有利（賭場優勢約降低 0.22%）。',
      h17Desc: '莊家拿到 A + 6（軟 17）時必須繼續補牌，直到達成硬 17 以上或軟 18 以上為止，對莊家較有利。',
      dealerExampleLabel: '莊家手牌範例：A + 6（軟 17）',
      dealerActionS17: '必須停牌（Stand）',
      dealerActionH17: '必須補牌（Hit）',
    },
    actions: {
      title: '玩家四種基本操作',
      subtitle: '了解每種合法行動的觸發條件與限制，避免違反牌桌規則。',
      items: [
        {
          code: 'Hit',
          name: '要牌（Hit）',
          condition: '手牌未爆牌且未停牌時皆可使用',
          desc: '向莊家再要 1 張牌，可連續要牌；若總點數超過 21 點即爆牌並立刻輸掉該手下注。',
        },
        {
          code: 'Stand',
          name: '停牌（Stand）',
          condition: '隨時可用',
          desc: '不再補牌，鎖定目前手牌總點數並結束此手行動，等待其他手牌及莊家補牌結算。',
        },
        {
          code: 'Double',
          name: '加倍下注（Double Down）',
          condition: '僅限首兩張牌（或允許 DAS 時之分牌後兩張牌）',
          desc: '將該手下注額加倍為 2 倍，但僅能再補發剛好 1 張牌，補牌後不論點數為何皆自動停牌結束。',
        },
        {
          code: 'Split',
          name: '分牌（Split）',
          condition: '首兩張為同點數對子（如 8+8、A+A、K+Q）',
          desc: '追加等額注碼將兩張牌拆成兩手各自獨立進行。本實驗室不允許連續分牌（No Resplit），且分牌 A 每手僅補 1 張牌即停牌（湊成 21 點計為一般 21 點，非天牌）。',
        },
      ],
    },
    payouts: {
      title: '賠付與勝負結算表',
      subtitle: '以單手初始下注 $100 為例說明各類結局的總取回金額與淨損益。',
      cols: {
        outcome: '結算結果',
        condition: '成立條件',
        ratio: '賠付比例',
        example: '下注 $100 結果',
      },
      rows: [
        {
          outcome: 'Natural Blackjack（天牌）',
          condition: '未分牌之首兩張為 A + 10 點牌，且莊家非天牌',
          ratio: '3 : 2',
          example: '取回 $250（淨賺 +$150）',
        },
        {
          outcome: '一般獲勝（Win）',
          condition: '玩家未爆牌，且點數高於莊家或莊家爆牌',
          ratio: '1 : 1',
          example: '取回 $200（淨賺 +$100）',
        },
        {
          outcome: '平手和局（Push）',
          condition: '玩家與莊家同點數，或雙方同時為 Natural Blackjack',
          ratio: '退還本金',
          example: '取回 $100（淨損益 $0）',
        },
        {
          outcome: '落敗 / 爆牌（Loss / Bust）',
          condition: '玩家點數超過 21（先爆必輸），或未爆但點數小於莊家',
          ratio: '沒收注碼',
          example: '取回 $0（淨損 -$100）',
        },
      ],
      bustNote: '關鍵規則：玩家若在自己回合先爆牌，無論莊家後續是否爆牌，該手皆立即判輸；這也是賭場在 21 點中主要的數學優勢來源。',
    },
    variants: {
      title: '規則變體與實驗室術語',
      items: [
        {
          term: 'S17 vs H17',
          desc: '決定莊家拿到軟 17（如 A+6）時停牌或要牌；本系統支援在牌桌、策略表與模擬器中自由切換比較。',
        },
        {
          term: 'DAS（Double After Split）',
          desc: '是否允許分牌後的兩張手牌執行加倍下注。開啟 DAS 能顯著提升分牌對子的期望值。',
        },
        {
          term: '6:5 vs 3:2 天牌賠率',
          desc: '標準 3:2 賠率對玩家有利；若賭桌將 Natural Blackjack 降為 6:5（下注 $100 僅賺 $120），玩家期望值會大幅下降約 1.4%。',
        },
        {
          term: 'Hi-Lo 算牌計分',
          desc: '2–6 計 +1、7–9 計 0、10–A 計 -1。將流水數（Running Count）除以剩餘副數即得真數（True Count），用以評估剩餘牌堆高低牌比例。',
        },
      ],
    },
  },
  en: {
    heroTitle: 'Complete Blackjack Rules & Math Guide',
    heroSubtitle:
      'Learn card valuation, round flow, dealer soft-17 behavior, legal player actions, payouts, and the rule variants modeled in Blackjack Lab.',
    quickActionPlay: 'Play on Table',
    quickActionMatrix: 'Open Strategy Matrix',
    sandbox: {
      title: 'Interactive Hand Total Calculator',
      subtitle: 'Click cards or presets below to see how Aces dynamically shift between 11 (Soft) and 1 (Hard).',
      presetsLabel: 'Classic Hand Examples',
      presets: [
        { label: 'A + 7 (Soft 18)', cards: ['A', '7'] },
        { label: 'A + 7 + 9 (Hard 17)', cards: ['A', '7', '9'] },
        { label: 'A + A + 9 (Soft 21)', cards: ['A', 'A', '9'] },
        { label: 'A + K (Natural BJ)', cards: ['A', 'K'] },
        { label: '10 + 6 + 8 (Bust 24)', cards: ['10', '6', '8'] },
      ],
      addCardLabel: 'Add a card to test evaluation:',
      clearBtn: 'Clear',
      emptyHint: 'Select at least one card to evaluate its total',
      statusSoft: 'Soft Hand · Contains an Ace counted as 11; taking one more card cannot bust',
      statusHard: 'Hard Hand · No Ace can count as 11 without exceeding 21',
      statusNaturalBj: 'Natural Blackjack · Initial 2-card 21 pays 3:2 by default',
      statusBust: 'Bust · Hand total exceeds 21 and loses immediately',
      status21: 'Regular 21 · 3+ card 21 pays standard 1:1',
      totalLabel: 'Hand Total',
      cardValuesTitle: 'Card Point Values',
      cardValues: [
        { rank: '2 – 10', value: 'Face value (2 through 10 points)' },
        { rank: 'J / Q / K', value: 'All face cards count as 10 points' },
        { rank: 'Ace (A)', value: 'Counts as 11 or 1, automatically maximizing total ≤ 21' },
      ],
    },
    flow: {
      title: 'Round Progression',
      steps: [
        {
          step: '01',
          title: 'Wager & Initial Deal',
          desc: 'Players place bets, then receive 2 cards each while the dealer receives 1 face-up upcard and 1 hidden hole card.',
        },
        {
          step: '02',
          title: 'Natural Blackjack & Peek',
          desc: 'An initial 2-card A + 10-value hand is a Natural Blackjack. With Dealer Peek enabled, the dealer checks for Natural BJ when showing A or 10.',
        },
        {
          step: '03',
          title: 'Player Turns',
          desc: 'Acting clockwise, each player chooses Hit, Stand, Double Down, or Split until every hand stands, doubles, or busts (> 21).',
        },
        {
          step: '04',
          title: 'Dealer Resolution & Settlement',
          desc: 'Once live player hands finish, the dealer reveals the hole card, draws on ≤ 16 and stops on ≥ 17, then settles every hand.',
        },
      ],
      dealerRuleTitle: 'Interactive Comparison: Dealer S17 vs H17',
      s17Label: 'S17 (Stand Soft 17)',
      h17Label: 'H17 (Hit Soft 17)',
      s17Desc: 'The dealer must stand on A + 6 (Soft 17). Better for the player by ~0.22% EV.',
      h17Desc: 'The dealer must hit on A + 6 (Soft 17) until reaching Hard 17+ or Soft 18+, increasing house edge.',
      dealerExampleLabel: 'Dealer Hand Example: A + 6 (Soft 17)',
      dealerActionS17: 'Must Stand',
      dealerActionH17: 'Must Hit',
    },
    actions: {
      title: 'Four Core Player Actions',
      subtitle: 'Understand the exact eligibility and limits of every legal move.',
      items: [
        {
          code: 'Hit',
          name: 'Hit',
          condition: 'Available whenever hand is active and under 21',
          desc: 'Draw another card. You may hit repeatedly until you stand or bust above 21.',
        },
        {
          code: 'Stand',
          name: 'Stand',
          condition: 'Always available on your turn',
          desc: 'Keep your current total and end action on this hand.',
        },
        {
          code: 'Double',
          name: 'Double Down',
          condition: 'Initial 2 cards only (or after split when DAS is enabled)',
          desc: 'Double your wager, receive exactly 1 more card, and automatically stand regardless of the drawn card.',
        },
        {
          code: 'Split',
          name: 'Split Pair',
          condition: 'Initial 2 cards of equal value (e.g., 8+8, A+A, K+Q)',
          desc: 'Match your original wager to separate the pair into two independent hands. No resplitting in this lab; split Aces receive 1 card each (21 counts as regular 21, not Natural BJ).',
        },
      ],
    },
    payouts: {
      title: 'Payout & Settlement Table',
      subtitle: 'Illustrated with a $100 initial wager per hand.',
      cols: {
        outcome: 'Outcome',
        condition: 'Condition',
        ratio: 'Payout',
        example: 'On a $100 Bet',
      },
      rows: [
        {
          outcome: 'Natural Blackjack',
          condition: 'Unsplit 2-card A + 10-value hand when dealer has no Natural BJ',
          ratio: '3 : 2',
          example: 'Returns $250 (+$150 net)',
        },
        {
          outcome: 'Win',
          condition: 'Unbusted total beats dealer, or dealer busts',
          ratio: '1 : 1',
          example: 'Returns $200 (+$100 net)',
        },
        {
          outcome: 'Push (Tie)',
          condition: 'Equal totals, or both sides have Natural Blackjack',
          ratio: 'Refund',
          example: 'Returns $100 ($0 net)',
        },
        {
          outcome: 'Loss / Bust',
          condition: 'Player busts (> 21) first, or finishes below dealer total',
          ratio: 'Forfeit',
          example: 'Returns $0 (-$100 net)',
        },
      ],
      bustNote: 'Key rule: If you bust during your turn, you lose immediately even if the dealer later busts—this asymmetry is the primary source of house edge.',
    },
    variants: {
      title: 'Rule Variants & Lab Terminology',
      items: [
        {
          term: 'S17 vs H17',
          desc: 'Controls whether the dealer stands or hits on Soft 17 (A+6). Toggle freely in Play Table, Strategy Matrix, and Simulators.',
        },
        {
          term: 'DAS (Double After Split)',
          desc: 'Allows doubling down on the two-card hands created after splitting a pair, improving player EV.',
        },
        {
          term: '3:2 vs 6:5 Blackjack',
          desc: 'Standard 3:2 pays $150 on $100. Dropping to 6:5 ($120 on $100) costs the player roughly 1.4% EV.',
        },
        {
          term: 'Hi-Lo Card Counting',
          desc: 'Tags 2–6 as +1, 7–9 as 0, and 10–A as -1. Dividing Running Count by remaining decks gives the True Count.',
        },
      ],
    },
  },
} as const;
