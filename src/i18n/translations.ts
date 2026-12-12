import type { HandOutcome } from '../types/blackjack';

export type Locale = 'zh-TW' | 'en';
export type Theme = 'light' | 'dark';

export const ACTION_LABELS: Record<Locale, Record<string, string>> = {
  'zh-TW': {
    hit: '要牌',
    stand: '停牌',
    double_down: '加倍下注',
    split: '分牌',
  },
  en: {
    hit: 'Hit',
    stand: 'Stand',
    double_down: 'Double Down',
    split: 'Split',
  },
};

export function formatActionName(action: string, locale: Locale): string {
  const dict = ACTION_LABELS[locale] as Record<string, string>;
  return dict[action] ?? action.replace('_', ' ');
}

export function formatOutcomeLabel(outcome: HandOutcome, locale: Locale): string {
  if (locale === 'en') {
    switch (outcome) {
      case 'natural_blackjack':
        return 'NATURAL BLACKJACK · 3:2';
      case 'win':
        return 'WIN · 1:1';
      case 'push':
        return 'PUSH · REFUNDED';
      case 'bust':
        return 'BUST · OVER 21';
      case 'loss':
        return 'LOSS · DEALER HIGHER';
    }
  }
  switch (outcome) {
    case 'natural_blackjack':
      return '天牌 21 點 · 3:2 賠付';
    case 'win':
      return '玩家獲勝 · 1:1 賠付';
    case 'push':
      return '平手和局 · 退回注碼';
    case 'bust':
      return '爆牌出局 · 超過 21 點';
    case 'loss':
      return '莊家較大 · 本手落敗';
  }
}

export function formatStrategyKeyLabel(playerKey: string, locale: Locale): string {
  if (locale === 'en') return playerKey;
  if (playerKey.startsWith('Hard ')) {
    return `硬牌 ${playerKey.slice(5)}`;
  }
  if (playerKey.startsWith('Soft ')) {
    return `軟牌 ${playerKey.slice(5)}`;
  }
  if (playerKey.startsWith('Pair ')) {
    return `對子 ${playerKey.slice(5)}`;
  }
  return playerKey;
}

export function formatLocalizedRationale(
  handCategory: string,
  playerKey: string,
  dealerUpcard: string,
  recommendedAction: string,
  fallbackRationale: string,
  locale: Locale,
): string {
  if (locale === 'en') return fallbackRationale;
  const handDesc = formatStrategyKeyLabel(playerKey, 'zh-TW');
  const actionDesc = formatActionName(recommendedAction, 'zh-TW');
  const categoryDesc =
    handCategory === 'pair' ? '對子牌型' : handCategory === 'soft' ? '軟牌（含 A=11）' : '硬牌總點';
  return `針對${categoryDesc}（${handDesc}）對上莊家明牌 ${dealerUpcard}，基本策略最佳解為「${actionDesc}」。`;
}

export const translations = {
  'zh-TW': {
    app: {
      brandName: 'Blackjack Lab',
      brandSubtitle: '遊戲引擎與機率研究平台',
      navAria: '主要功能導覽',
      nav: {
        play: '牌桌實戰',
        montecarlo: '蒙地卡羅 EV',
        spot: '單局期望值分析',
        strategy: '基本策略表',
      },
      cta: {
        play: '重設並開新局',
        montecarlo: '執行模擬',
        spot: '分析此局面',
        strategy: '前往牌桌測試',
      },
      toolbar: {
        sectionDescriptions: {
          play: '互動式對戰桌面：支援 Hi-Lo 即時算牌、策略訓練測驗與本金風控管理',
          montecarlo: 'Python 引擎大規模蒙地卡羅模擬：支援算牌動態下注、破產風險與凱利公式分析',
          spot: '指定手牌與莊家明牌之條件期望值（Hit / Stand / Double / Split）比較',
          strategy: '依 S17 / H17 與分牌後加倍規則動態切換的完整基本策略決策矩陣',
        },
        languageLabel: '語言',
        switchToLight: '淺色模式',
        switchToDark: '深色模式',
      },
      footerLeft: 'Blackjack Lab v1.0 · 核心遊戲與機率模擬引擎運行於 Python 3 + FastAPI',
      footerRight: '快捷鍵：H 要牌 · S 停牌 · D 加倍 · P 分牌 · Space 下一局',
    },
    card: {
      hidden: '暗牌',
      hiddenAria: '隱藏暗牌',
    },
    game: {
      deckSingle: '單副 52 張標準牌',
      deckMulti: (n: number) => `${n} 副牌鞋`,
      s17Badge: '莊家軟 17 停牌 (S17)',
      h17Badge: '莊家軟 17 要牌 (H17)',
      faceUpBadge: '明牌模式',
      faceDownBadge: '暗牌隱私保護',
      cardsLeft: (n: number) => `剩餘牌數：${n}`,
      rounds: (n: number) => `已玩局數：${n}`,
      sessionNet: '累計損益：',
      dealerLabel: '莊家 DEALER',
      dealerTotalPrefix: '總點數：',
      dealerBust: '（爆牌）',
      dealerNaturalBj: '（天牌 21 點）',
      dealerSoft: '（軟牌）',
      dealerShowing: (v: number) => `明牌點數：${v} + 暗牌`,
      tableBanner: (s17: boolean) =>
        `天牌 21 點賠付 3:2 · 莊家軟 17 ${s17 ? '停牌' : '要牌'} · 禁止連續分牌`,
      authorizedView: '已驗證視角',
      maskedByApi: 'API 層遮罩隱私',
      activeTurn: '輪到此手行動',
      handTotal: (total: number, isSoft: boolean) =>
        `點數：${total}${isSoft ? '（軟牌）' : ''}`,
      cardsHidden: '手牌已遮罩',
      betPrefix: '下注：',
      doubled: '已加倍',
      hintPrefix: '基本策略建議：',
      hintVs: '對陣莊家',
      counting: {
        title: 'Hi-Lo 算牌器',
        runningCount: '流水數 RC',
        trueCount: '真數 TC',
        decksRem: (d: string) => `剩餘 ${d} 副`,
        showCount: '顯示計數',
        quizHideCount: '心算測驗隱藏',
        revealTemp: '暫時查看',
        hideAgain: '恢復隱藏',
        suggestedBet: (mult: number, amt: number) =>
          mult > 1 ? `正優勢 TC · 建議 ${mult}x ($${amt})` : `無優勢 · 維持基本注 ($${amt})`,
        tagLegend: '2–6 (+1) · 7–9 (0) · 10–A (-1)',
      },
      trainer: {
        modeLabel: '訓練與提示模式',
        assistMode: '即時提示',
        quizMode: '測驗批改',
        offMode: '純淨對戰',
        correctTitle: '✓ 最佳基本策略決策',
        mistakeTitle: (chosen: string, optimal: string, loss: number) =>
          `✕ 策略偏差：你選擇「${chosen}」，最佳解為「${optimal}」（預估損失約 ${loss.toFixed(2)}% EV）`,
        statsTitle: '策略訓練與錯題覆盤',
        resetStats: '清除紀錄',
        accuracy: '決策正確率',
        decisionsCount: (ok: number, total: number) => `${ok} / ${total} 最佳`,
        evLossTotal: '累計 EV 損失',
        noMistakes: '目前尚無策略失誤紀錄，在「測驗批改」模式下每次操作都會即時評分。',
        recentMistakes: '近期錯題紀錄',
        inspectSpot: '分析局面',
        mistakeLine: (hand: string, upcard: string, chosen: string, optimal: string, loss: number) =>
          `${hand} vs ${upcard}：選了 ${chosen}（應選 ${optimal}，-${loss.toFixed(1)}% EV）`,
      },
      bankroll: {
        title: '資金管理與風控',
        initialLabel: '初始本金',
        currentLabel: '目前籌碼',
        peakLabel: '最高峰值',
        drawdownLabel: '最大回撤',
        resetBtn: '重設籌碼',
        applySuggested: '套用 TC 建議注碼',
        insufficientError: '目前籌碼不足以下注此金額，請調低注碼或重設初始本金。',
        bankruptBanner: '籌碼已歸零！請調整初始本金並點擊「重設籌碼」繼續練習。',
      },
      actions: {
        hit: '要牌 (H)',
        stand: '停牌 (S)',
        doubleDown: '加倍 (D)',
        split: '分牌 (P)',
        dealNextRound: '發下一局',
        dealRound: '開始發牌',
      },
      configTitle: '牌桌規則設定',
      resetShoe: '重洗牌靴',
      deckLabel: '牌組 / 牌靴副數',
      deckBtn1: '1 副牌',
      deckBtnN: (n: number) => `${n} 副牌`,
      soft17Label: '莊家軟 17 規則',
      s17Btn: '停牌 (S17)',
      h17Btn: '要牌 (H17)',
      visibilityLabel: '發牌隱私模式',
      faceUpBtn: '明牌公開',
      faceDownBtn: '暗牌隔離',
      seatsLabel: '座位人數',
      seat1Btn: '單人對戰',
      seat2Btn: '雙座 (Alice & Bob)',
      tableSoundLabel: '桌面音效',
      unmuteAria: '開啟音效',
      muteAria: '關閉音效',
      muted: '已靜音',
      soundOn: '開啟',
      perspectiveTitle: 'API 權限與視角切換',
      perspectiveDescPre: '透過選定座位的 Bearer 權杖請求 ',
      perspectiveDescPost: '。在暗牌模式下，FastAPI 會於路由層過濾未授權玩家的手牌資訊再回傳 JSON。',
      observerBtn: '旁觀者（無權杖）',
      errors: {
        initFailed: '無法建立 21 點牌桌連線。',
        switchFailed: '切換視角權限失敗。',
        dealFailed: '無法開始下一局發牌。',
        missingToken: '缺少該座位的授權權杖。',
        rejected: '遊戲引擎拒絕此操作。',
      },
    },
    monteCarlo: {
      title: '蒙地卡羅模擬參數',
      subtitle: '執行牌靴模擬，比較基本策略與 Hi-Lo 算牌動態下注之優勢及風險。',
      trials: '模擬試驗局數',
      penetration: '切牌深度 (Penetration)',
      decksInShoe: '牌靴副數',
      strategyPolicy: '玩家策略模型',
      policies: {
        basic_strategy: '最佳基本策略 (平注)',
        hilo_spread: 'Hi-Lo 算牌動態下注 (基本策略 + 算牌)',
        mimic_dealer: '模仿莊家 (<17 必拿牌)',
        never_bust: '保守不爆牌 (≥12 停牌)',
      },
      hiloSpreadLabel: '算牌注碼擴張倍率 (Bet Spread)',
      initialBankrollLabel: '模擬初始本金',
      kellyFractionLabel: '凱利風險係數',
      kellyOptions: {
        quarter: '1/4 凱利',
        half: '1/2 凱利',
        full: '全凱利',
      },
      soft17Rule: '軟 17 規則',
      bjPayout: 'BJ 賠率',
      rngSeed: '隨機種子 Seed（選填）',
      seedPlaceholder: '留空則每次隨機抽取',
      runBtn: '執行模擬',
      runningBtn: '模擬運算中...',
      kpi: {
        ev: '每底注期望值 (EV)',
        roiSub: (roi: number, avgBet: number) =>
          `資金報酬率 ROI：${roi >= 0 ? `+${roi.toFixed(2)}%` : `${roi.toFixed(2)}%`} · 均注 $${avgBet.toFixed(0)}`,
        handsResolved: (n: number) => `共結算 ${n.toLocaleString()} 手牌`,
        ci95: '95% 信賴區間',
        se: (se: string) => `標準誤：±${se}%`,
        wpl: '勝率 / 和局 / 敗率',
        unitNet: '累計損益：',
        bjBust: '天牌 BJ 率 / 爆牌率',
      },
      riskPanel: {
        title: '資金管理、破產風險與凱利準則分析',
        finalBankroll: '期末資金',
        peakMin: (peak: number, min: number) => `峰值 $${peak.toLocaleString()} · 最低 $${min.toLocaleString()}`,
        ror: '破產機率 (Risk of Ruin)',
        maxDrawdown: (dd: number, ruined: boolean) =>
          `最大回撤 ${dd.toFixed(1)}%${ruined ? ' · 模擬中曾破產' : ''}`,
        kellyFull: '全凱利最佳比例 (Full Kelly)',
        kellyRec: (amt: number, frac: number) =>
          amt > 0
            ? `${frac === 0.25 ? '1/4' : frac === 0.5 ? '1/2' : '全'}凱利建議均注：$${amt.toFixed(0)}`
            : '負期望值策略，凱利建議為不下注 ($0)',
        avgBet: '平均單局投入本金',
        spreadSummary: (mode: string, spread: number) =>
          mode === 'hilo_spread' ? `Hi-Lo 1–${spread}x 動態調整` : '固定 1x 平注',
      },
      chart1Title: '累計期望值收斂曲線',
      chart1Sub: (n: number) => `${n.toLocaleString()} 次模擬局數之 EV (%) 變化`,
      chart1TooltipName: '累計 EV',
      chart1TooltipLabel: (trial: number) => `第 ${trial.toLocaleString()} 局`,
      chartBankrollTitle: '模擬資金淨值曲線 (Bankroll Trajectory)',
      chartBankrollSub: (init: number) => `初始本金 $${init.toLocaleString()} 之資金走勢`,
      chartBankrollTooltipName: '當前資金',
      chart2Title: '依莊家明牌分類之條件期望值',
      chart2Sub: '正值長條代表對上莊家弱牌時玩家具備正期望優勢',
      chart2TooltipName: '期望值 EV',
      chart2TooltipLabel: (upcard: string) => `莊家明牌：${upcard}`,
      errors: {
        invalidSeed: 'Seed 必須為整數或保持空白。',
        failed: '蒙地卡羅模擬執行失敗。',
      },
    },
    spot: {
      title: '殘局 / 單局分析條件',
      subtitle: '對特定首兩張手牌與莊家明牌進行條件模擬。',
      card1: '玩家第一張牌',
      card2: '玩家第二張牌',
      dealerUpcard: '莊家明牌',
      simulationsPerAction: '每種操作模擬次數',
      decks: '牌組副數',
      soft17Rule: '莊家軟 17',
      s17Btn: '停牌 S17',
      h17Btn: '要牌 H17',
      analyzeBtn: '分析局面 EV',
      analyzingBtn: '計算各操作 EV 中...',
      tableTitle: '各合法操作之期望值比較',
      handLabel: '手牌組合：',
      dealerShort: '莊家：',
      actionCol: '操作選項',
      evCol: '期望值 EV (%)',
      winCol: '勝率',
      pushCol: '和局率',
      lossCol: '敗率',
      optimalTag: '最佳解',
      chart1Title: '各操作期望值長條圖',
      chart1TooltipName: '期望值 EV',
      chart2Title: '莊家最終結果機率分布',
      chart2Sub: '給定明牌且扣除已見手牌後之條件機率',
      chart2TooltipName: '發生機率',
      dealerOutcomeLabels: {
        BJ: '天牌 21',
        'Natural BJ': '天牌 21',
        '17': '17 點',
        '18': '18 點',
        '19': '19 點',
        '20': '20 點',
        '21': '21 點',
        Bust: '爆牌',
      } as Record<string, string>,
      errors: {
        failed: '單局期望值分析失敗。',
      },
    },
    strategy: {
      title: 'Blackjack Lab 基本策略表',
      subtitle: '與 Python 引擎及即時提示完全同步之最佳決策表，請依莊家軟 17 與 DAS 規則切換檢視。',
      s17Btn: '軟 17 停牌 (S17)',
      h17Btn: '軟 17 要牌 (H17)',
      dasOn: '允許分牌後加倍 (DAS)',
      dasOff: '禁止分牌後加倍 (No DAS)',
      legend: {
        H: 'H = 要牌 (Hit)',
        S: 'S = 停牌 (Stand)',
        D: 'D = 加倍，若不可則要牌',
        Ds: 'Ds = 加倍，若不可則停牌',
        P: 'P = 分牌 (Split)',
      },
      handCol: '手牌',
      sections: {
        hard: '硬牌總點 (Hard Totals)',
        soft: '軟牌總點 (Soft Totals)',
        pair: '對子分牌 (Pairs)',
      },
      errors: {
        loadFailed: '無法載入基本策略矩陣。',
      },
    },
  },
  en: {
    app: {
      brandName: 'Blackjack Lab',
      brandSubtitle: 'Game Engine & Probability Research',
      navAria: 'Primary navigation',
      nav: {
        play: 'Play Table',
        montecarlo: 'Monte Carlo EV',
        spot: 'Spot Analyzer',
        strategy: 'Strategy Matrix',
      },
      cta: {
        play: 'New Table',
        montecarlo: 'Run Simulation',
        spot: 'Analyze Spot',
        strategy: 'Test on Table',
      },
      toolbar: {
        sectionDescriptions: {
          play: 'Interactive table with Hi-Lo card counting, strategy trainer quiz, and bankroll controls',
          montecarlo: 'Large-scale Monte Carlo trials with Hi-Lo bet spread, Risk of Ruin, and Kelly sizing',
          spot: 'Conditional EV comparison (Hit / Stand / Double / Split) for any starting spot',
          strategy: 'Optimal decision matrix synchronized with S17 / H17 and DAS rule toggles',
        },
        languageLabel: 'Language',
        switchToLight: 'Light Mode',
        switchToDark: 'Dark Mode',
      },
      footerLeft: 'Blackjack Lab v1.0 · Core Engine & Simulation Research powered by Python 3 + FastAPI',
      footerRight: 'Keyboard: H Hit · S Stand · D Double · P Split · Space Next Round',
    },
    card: {
      hidden: 'HIDDEN',
      hiddenAria: 'Hidden card',
    },
    game: {
      deckSingle: '1-Deck Standard',
      deckMulti: (n: number) => `${n}-Deck Shoe`,
      s17Badge: 'Stand Soft 17 (S17)',
      h17Badge: 'Hit Soft 17 (H17)',
      faceUpBadge: 'Face-up Mode',
      faceDownBadge: 'Face-down Privacy',
      cardsLeft: (n: number) => `Cards left: ${n}`,
      rounds: (n: number) => `Rounds: ${n}`,
      sessionNet: 'Session Net: ',
      dealerLabel: 'DEALER',
      dealerTotalPrefix: 'Total: ',
      dealerBust: ' (BUST)',
      dealerNaturalBj: ' (NATURAL BJ)',
      dealerSoft: ' (Soft)',
      dealerShowing: (v: number) => `Showing: ${v} + Hole Card`,
      tableBanner: (s17: boolean) =>
        `Blackjack pays 3 to 2 · Dealer ${s17 ? 'stands' : 'hits'} on Soft 17 · No Resplit`,
      authorizedView: 'Authorized View',
      maskedByApi: 'Masked by API',
      activeTurn: 'ACTIVE TURN',
      handTotal: (total: number, isSoft: boolean) =>
        `Total: ${total}${isSoft ? ' (Soft)' : ''}`,
      cardsHidden: 'Cards Hidden',
      betPrefix: 'Bet: ',
      doubled: 'DOUBLED',
      hintPrefix: 'Basic Strategy suggests ',
      hintVs: 'vs',
      counting: {
        title: 'Hi-Lo Counter',
        runningCount: 'Running RC',
        trueCount: 'True Count',
        decksRem: (d: string) => `${d} decks left`,
        showCount: 'Visible',
        quizHideCount: 'Mental Quiz',
        revealTemp: 'Peek',
        hideAgain: 'Hide',
        suggestedBet: (mult: number, amt: number) =>
          mult > 1 ? `Positive TC · Ramp ${mult}x ($${amt})` : `Neutral/Neg · Min Bet ($${amt})`,
        tagLegend: '2–6 (+1) · 7–9 (0) · 10–A (-1)',
      },
      trainer: {
        modeLabel: 'Strategy Guidance Mode',
        assistMode: 'Live Hint',
        quizMode: 'Trainer Quiz',
        offMode: 'Off',
        correctTitle: '✓ Optimal Basic Strategy Decision',
        mistakeTitle: (chosen: string, optimal: string, loss: number) =>
          `✕ Mistake: Chose ${chosen}, optimal is ${optimal} (est. -${loss.toFixed(2)}% EV)`,
        statsTitle: 'Strategy Trainer & Mistake Log',
        resetStats: 'Reset Stats',
        accuracy: 'Accuracy',
        decisionsCount: (ok: number, total: number) => `${ok} / ${total} optimal`,
        evLossTotal: 'Total EV Loss',
        noMistakes: 'No mistakes logged yet. Play in Trainer Quiz mode to grade every decision.',
        recentMistakes: 'Recent Mistakes',
        inspectSpot: 'Inspect Spot',
        mistakeLine: (hand: string, upcard: string, chosen: string, optimal: string, loss: number) =>
          `${hand} vs ${upcard}: played ${chosen} (best ${optimal}, -${loss.toFixed(1)}% EV)`,
      },
      bankroll: {
        title: 'Bankroll & Risk Management',
        initialLabel: 'Starting Bankroll',
        currentLabel: 'Current Stack',
        peakLabel: 'Peak Stack',
        drawdownLabel: 'Max Drawdown',
        resetBtn: 'Reset Stack',
        applySuggested: 'Use TC Bet',
        insufficientError: 'Bet exceeds your current bankroll. Lower the bet or reset bankroll.',
        bankruptBanner: 'Bankroll depleted! Reset your starting bankroll to keep playing.',
      },
      actions: {
        hit: 'Hit (H)',
        stand: 'Stand (S)',
        doubleDown: 'Double Down (D)',
        split: 'Split (P)',
        dealNextRound: 'Deal Next Round',
        dealRound: 'Deal Round',
      },
      configTitle: 'Table Configuration',
      resetShoe: 'Reset Shoe',
      deckLabel: 'Deck / Shoe Size',
      deckBtn1: '1 Deck',
      deckBtnN: (n: number) => `${n} Decks`,
      soft17Label: 'Dealer Soft 17 Rule',
      s17Btn: 'Stand (S17)',
      h17Btn: 'Hit (H17)',
      visibilityLabel: 'Card Visibility Mode',
      faceUpBtn: 'Face-up',
      faceDownBtn: 'Face-down',
      seatsLabel: 'Table Seats',
      seat1Btn: 'Single Player',
      seat2Btn: '2-Seat (Alice & Bob)',
      tableSoundLabel: 'Table Sound',
      unmuteAria: 'Unmute sound',
      muteAria: 'Mute sound',
      muted: 'Muted',
      soundOn: 'On',
      perspectiveTitle: 'API Viewer Perspective',
      perspectiveDescPre: 'Queries ',
      perspectiveDescPost:
        ' with the selected seat Bearer token. In Face-down mode, FastAPI masks unauthorized hands at the route layer before returning JSON.',
      observerBtn: 'Observer (No Token)',
      errors: {
        initFailed: 'Unable to start Blackjack table.',
        switchFailed: 'Failed to switch viewer perspective.',
        dealFailed: 'Unable to deal next round.',
        missingToken: 'Missing seat authorization token.',
        rejected: 'Action rejected by game engine.',
      },
    },
    monteCarlo: {
      title: 'Simulation Parameters',
      subtitle: 'Run full-shoe trials comparing flat Basic Strategy vs. Hi-Lo bet spreading & risk.',
      trials: 'Trials',
      penetration: 'Shoe Penetration',
      decksInShoe: 'Decks in Shoe',
      strategyPolicy: 'Player Strategy Policy',
      policies: {
        basic_strategy: 'Optimal Basic Strategy (Flat)',
        hilo_spread: 'Hi-Lo Card Counting + Bet Spread',
        mimic_dealer: 'Mimic Dealer (Hit < 17)',
        never_bust: 'Never Bust (Stand ≥ 12)',
      },
      hiloSpreadLabel: 'Max Hi-Lo Bet Spread',
      initialBankrollLabel: 'Initial Bankroll',
      kellyFractionLabel: 'Kelly Criterion Fraction',
      kellyOptions: {
        quarter: '1/4 Kelly',
        half: '1/2 Kelly',
        full: 'Full Kelly',
      },
      soft17Rule: 'Soft 17 Rule',
      bjPayout: 'BJ Payout',
      rngSeed: 'RNG Seed (Optional)',
      seedPlaceholder: 'Random if blank',
      runBtn: 'Run Simulation',
      runningBtn: 'Running Simulation...',
      kpi: {
        ev: 'Expected Value (EV)',
        roiSub: (roi: number, avgBet: number) =>
          `Capital ROI: ${roi >= 0 ? `+${roi.toFixed(2)}%` : `${roi.toFixed(2)}%`} · Avg Bet $${avgBet.toFixed(0)}`,
        handsResolved: (n: number) => `${n.toLocaleString()} hands resolved`,
        ci95: '95% Confidence Interval',
        se: (se: string) => `SE: ±${se}%`,
        wpl: 'Win / Push / Loss',
        unitNet: 'Unit net: ',
        bjBust: 'Natural BJ & Bust',
      },
      riskPanel: {
        title: 'Bankroll, Risk of Ruin & Kelly Sizing',
        finalBankroll: 'Final Bankroll',
        peakMin: (peak: number, min: number) => `Peak $${peak.toLocaleString()} · Min $${min.toLocaleString()}`,
        ror: 'Risk of Ruin (RoR)',
        maxDrawdown: (dd: number, ruined: boolean) =>
          `Max Drawdown ${dd.toFixed(1)}%${ruined ? ' · Hit $0' : ''}`,
        kellyFull: 'Full Kelly Fraction',
        kellyRec: (amt: number, frac: number) =>
          amt > 0
            ? `${frac === 0.25 ? '1/4' : frac === 0.5 ? '1/2' : 'Full'} Kelly Suggested Bet: $${amt.toFixed(0)}`
            : 'Negative EV — Kelly suggests $0 wager',
        avgBet: 'Average Initial Bet',
        spreadSummary: (mode: string, spread: number) =>
          mode === 'hilo_spread' ? `Hi-Lo 1–${spread}x Ramp` : 'Flat 1x Wager',
      },
      chart1Title: 'Cumulative Expected Value Convergence',
      chart1Sub: (n: number) => `EV (%) across ${n.toLocaleString()} simulated trials`,
      chart1TooltipName: 'Cumulative EV',
      chart1TooltipLabel: (trial: number) => `Trial ${trial.toLocaleString()}`,
      chartBankrollTitle: 'Simulated Bankroll Trajectory',
      chartBankrollSub: (init: number) => `Bankroll path from $${init.toLocaleString()} starting capital`,
      chartBankrollTooltipName: 'Bankroll',
      chart2Title: 'Conditional Player EV by Dealer Upcard',
      chart2Sub: 'Positive bars indicate player advantage against weak upcards',
      chart2TooltipName: 'Expected Value',
      chart2TooltipLabel: (upcard: string) => `Dealer Upcard: ${upcard}`,
      errors: {
        invalidSeed: 'Seed must be an integer or left blank.',
        failed: 'Simulation failed.',
      },
    },
    spot: {
      title: 'Spot Configuration',
      subtitle: 'Evaluate conditional EV for a fixed starting hand and upcard.',
      card1: 'Card 1',
      card2: 'Card 2',
      dealerUpcard: 'Dealer Upcard',
      simulationsPerAction: 'Simulations per Action',
      decks: 'Decks',
      soft17Rule: 'Dealer Soft 17',
      s17Btn: 'Stand S17',
      h17Btn: 'Hit H17',
      analyzeBtn: 'Analyze Spot EV',
      analyzingBtn: 'Analyzing Spot...',
      tableTitle: 'Action Expected Value Comparison',
      handLabel: 'Hand:',
      dealerShort: 'Dealer:',
      actionCol: 'Action',
      evCol: 'EV (%)',
      winCol: 'Win %',
      pushCol: 'Push %',
      lossCol: 'Loss %',
      optimalTag: 'Optimal',
      chart1Title: 'EV by Legal Action',
      chart1TooltipName: 'Expected Value',
      chart2Title: 'Dealer Final Outcome Distribution',
      chart2Sub: 'Conditioned on upcard & removed player cards',
      chart2TooltipName: 'Probability',
      dealerOutcomeLabels: {
        BJ: 'Natural BJ',
        'Natural BJ': 'Natural BJ',
        '17': '17',
        '18': '18',
        '19': '19',
        '20': '20',
        '21': '21',
        Bust: 'Bust',
      } as Record<string, string>,
      errors: {
        failed: 'Spot analysis failed.',
      },
    },
    strategy: {
      title: 'Blackjack Lab Basic Strategy Matrix',
      subtitle: 'Exact optimal policy used by the live table hint and Monte Carlo simulator. Toggle S17/H17 and Double After Split rules.',
      s17Btn: 'Stand Soft 17 (S17)',
      h17Btn: 'Hit Soft 17 (H17)',
      dasOn: 'Double After Split (DAS)',
      dasOff: 'No DAS',
      legend: {
        H: 'H = Hit',
        S: 'S = Stand',
        D: 'D = Double if allowed else Hit',
        Ds: 'Ds = Double if allowed else Stand',
        P: 'P = Split',
      },
      handCol: 'Hand',
      sections: {
        hard: 'Hard Totals',
        soft: 'Soft Totals',
        pair: 'Pairs',
      },
      errors: {
        loadFailed: 'Unable to load basic strategy matrix.',
      },
    },
  },
} as const;
