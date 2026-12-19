import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Bot,
  CheckCircle2,
  Eye,
  EyeOff,
  FastForward,
  GraduationCap,
  Lightbulb,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  StepForward,
  TrendingUp,
  Volume2,
  VolumeX,
  XCircle,
} from 'lucide-react';
import { useReducedMotion } from 'motion/react';
import {
  createGameSession,
  fetchGameState,
  simulateAIvsAI,
  startNewRound,
  stepAITurn,
  submitPlayerAction,
} from '../api/client';
import { usePreferences } from '../contexts/PreferencesContext';
import {
  formatActionName,
  formatLocalizedRationale,
  formatOutcomeLabel,
  formatStrategyKeyLabel,
} from '../i18n/translations';
import type {
  AIDecisionRecord,
  AISimulateSeatStat,
  AIType,
  DealMode,
  DecisionFeedback,
  HandOutcome,
  PlayerAction,
  PublicGameState,
  PublicHandView,
  Rank,
  SeatConfig,
  SeatMeta,
  StrategyAdvice,
  TablePlayMode,
} from '../types/blackjack';
import { playTone } from '../utils/sound';
import { PlayingCard } from './PlayingCard';
import { ShuffleAnimation } from './ShuffleAnimation';

interface GameTableViewProps {
  newTableSignal: number;
  onInspectSpot?: (card1: Rank, card2: Rank, upcard: Rank) => void;
}

type GuidanceMode = 'assist' | 'quiz' | 'off';

interface MistakeRecord {
  id: string;
  playerKey: string;
  dealerUpcard: string;
  chosenAction: PlayerAction;
  recommendedAction: PlayerAction;
  evLossPercent: number;
  playerCards: string[];
}

interface TrainerStats {
  totalDecisions: number;
  correctDecisions: number;
  totalEvLossPercent: number;
  mistakes: MistakeRecord[];
}

const TRAINER_STORAGE_KEY = 'blackjack_lab_trainer_stats_v1';
const BET_PRESETS = [10, 25, 50, 100, 250];
const BANKROLL_PRESETS = [1000, 2500, 5000, 10000];
const VALID_RANKS = new Set<Rank>(['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K']);

function loadTrainerStats(): TrainerStats {
  if (typeof window === 'undefined') {
    return { totalDecisions: 0, correctDecisions: 0, totalEvLossPercent: 0, mistakes: [] };
  }
  try {
    const raw = window.localStorage.getItem(TRAINER_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<TrainerStats>;
      if (
        typeof parsed.totalDecisions === 'number' &&
        typeof parsed.correctDecisions === 'number' &&
        typeof parsed.totalEvLossPercent === 'number' &&
        Array.isArray(parsed.mistakes)
      ) {
        return {
          totalDecisions: parsed.totalDecisions,
          correctDecisions: parsed.correctDecisions,
          totalEvLossPercent: parsed.totalEvLossPercent,
          mistakes: parsed.mistakes.slice(0, 12),
        };
      }
    }
  } catch {
    // Ignore storage read errors
  }
  return { totalDecisions: 0, correctDecisions: 0, totalEvLossPercent: 0, mistakes: [] };
}

function outcomeToneClass(outcome: HandOutcome | string): string {
  switch (outcome) {
    case 'natural_blackjack':
      return 'text-[#EAD07A]';
    case 'win':
      return 'text-emerald-300';
    case 'push':
      return 'text-slate-200';
    case 'bust':
    case 'loss':
      return 'text-rose-300';
    default:
      return 'text-slate-200';
  }
}

function canDoubleHand(hand: PublicHandView, allowDas: boolean): boolean {
  if (hand.cards.length !== 2 || hand.is_stood || hand.is_doubled || hand.is_split_aces) {
    return false;
  }
  if (hand.total !== null && (hand.total >= 21 || hand.is_bust)) {
    return false;
  }
  if (hand.is_split_hand && !allowDas) {
    return false;
  }
  return true;
}

function canSplitHand(hand: PublicHandView, splitByValue: boolean): boolean {
  if (
    hand.cards.length !== 2 ||
    hand.is_split_hand ||
    hand.is_stood ||
    hand.is_doubled ||
    hand.is_split_aces
  ) {
    return false;
  }
  const [c1, c2] = hand.cards;
  if (c1.hidden || c2.hidden || !c1.rank || !c2.rank) {
    return false;
  }
  if (splitByValue) {
    const val = (r: string): number => {
      if (r === 'A') return 11;
      if (['10', 'J', 'Q', 'K'].includes(r)) return 10;
      return Number(r);
    };
    return val(c1.rank) === val(c2.rank);
  }
  return c1.rank === c2.rank;
}

function getSuggestedMultiplier(trueCount: number): number {
  if (trueCount < 1.0) return 1;
  if (trueCount < 2.0) return 2;
  if (trueCount < 3.0) return 4;
  if (trueCount < 4.0) return 6;
  return 8;
}

export function GameTableView({ newTableSignal, onInspectSpot }: GameTableViewProps) {
  const { locale, t } = usePreferences();
  const prefersReducedMotion = useReducedMotion();

  const [numDecks, setNumDecks] = useState<number>(1);
  const [standOnSoft17, setStandOnSoft17] = useState<boolean>(true);
  const [dealMode, setDealMode] = useState<DealMode>('face_up');
  const [playMode, setPlayMode] = useState<TablePlayMode>('solo');
  const [pvaAi1, setPvaAi1] = useState<AIType>('basic_strategy');
  const [pvaAi2, setPvaAi2] = useState<AIType | 'none'>('none');
  const [arenaAi1, setArenaAi1] = useState<AIType>('basic_strategy');
  const [arenaAi2, setArenaAi2] = useState<AIType>('ev_maximizer');
  const [arenaAi3, setArenaAi3] = useState<AIType | 'none'>('random');

  const [betAmount, setBetAmount] = useState<number>(50);
  const [guidanceMode, setGuidanceMode] = useState<GuidanceMode>('assist');
  const [muted, setMuted] = useState<boolean>(false);

  // Feature 1: Hi-Lo Practice Counter visibility
  const [hideCountForQuiz, setHideCountForQuiz] = useState<boolean>(false);
  const [peekCount, setPeekCount] = useState<boolean>(false);

  // Feature 2: Trainer grading feedback & persisted stats
  const [lastFeedback, setLastFeedback] = useState<DecisionFeedback | null>(null);
  const [trainerStats, setTrainerStats] = useState<TrainerStats>(loadTrainerStats);

  // Feature 3: Bankroll & Risk Management
  const [startingBankroll, setStartingBankroll] = useState<number>(2500);
  const [currentBankroll, setCurrentBankroll] = useState<number>(2500);
  const [peakBankroll, setPeakBankroll] = useState<number>(2500);
  const [maxDrawdownPct, setMaxDrawdownPct] = useState<number>(0);

  // Game & AI Session state
  const [gameId, setGameId] = useState<string | null>(null);
  const [seatTokens, setSeatTokens] = useState<Record<string, string>>({});
  const [seatMeta, setSeatMeta] = useState<SeatMeta[]>([]);
  const [aiDecisionLog, setAiDecisionLog] = useState<AIDecisionRecord[]>([]);
  const [arenaSeatStats, setArenaSeatStats] = useState<AISimulateSeatStat[]>([]);
  const [arenaTotalSimRounds, setArenaTotalSimRounds] = useState<number>(0);
  const [roundNumber, setRoundNumber] = useState<number>(1);
  const [viewerPerspective, setViewerPerspective] = useState<string>('player_1');
  const [gameState, setGameState] = useState<PublicGameState | null>(null);
  const [strategyHint, setStrategyHint] = useState<StrategyAdvice | null>(null);

  const [sessionProfit, setSessionProfit] = useState<number>(0);
  const [roundsPlayed, setRoundsPlayed] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Visual shuffle & sequential deal locks
  const [isShuffling, setIsShuffling] = useState<boolean>(false);
  const [isDealing, setIsDealing] = useState<boolean>(false);
  const [dealEpoch, setDealEpoch] = useState<number>(0);
  const pendingPostShuffleRef = useRef<'init' | 'next_round' | null>(null);
  const dealTimerRef = useRef<number | null>(null);

  // AI vs AI auto-step playback state
  const [autoArenaRunning, setAutoArenaRunning] = useState<boolean>(false);
  const autoArenaCancelledRef = useRef<boolean>(false);
  const aiStepInFlightRef = useRef<boolean>(false);

  useEffect(() => {
    try {
      window.localStorage.setItem(TRAINER_STORAGE_KEY, JSON.stringify(trainerStats));
    } catch {
      // Ignore storage write errors
    }
  }, [trainerStats]);

  useEffect(() => {
    return () => {
      if (dealTimerRef.current !== null) {
        window.clearTimeout(dealTimerRef.current);
      }
      autoArenaCancelledRef.current = true;
    };
  }, []);

  const triggerDealWindow = useCallback(
    (cardCount: number) => {
      if (dealTimerRef.current !== null) {
        window.clearTimeout(dealTimerRef.current);
      }
      setDealEpoch((n) => n + 1);
      if (prefersReducedMotion || cardCount <= 0) {
        setIsDealing(false);
        return;
      }
      setIsDealing(true);
      const durationMs = Math.min(950, cardCount * 120 + 220);
      dealTimerRef.current = window.setTimeout(() => {
        setIsDealing(false);
        dealTimerRef.current = null;
      }, durationMs);
    },
    [prefersReducedMotion],
  );

  const buildSeatConfigs = useCallback((): SeatConfig[] => {
    if (playMode === 'solo') {
      return [{ player_id: 'player_1', seat_type: 'human', name: t.game.tableStatus.humanBadge }];
    }
    if (playMode === 'dual') {
      return [
        { player_id: 'alice', seat_type: 'human', name: 'Alice' },
        { player_id: 'bob', seat_type: 'human', name: 'Bob' },
      ];
    }
    if (playMode === 'player_vs_ai') {
      const list: SeatConfig[] = [
        { player_id: 'player_1', seat_type: 'human', name: t.game.tableStatus.humanBadge },
        {
          player_id: 'ai_1',
          seat_type: pvaAi1,
          name: `${t.game.aiMode.aiShortNames[pvaAi1]} #1`,
        },
      ];
      if (pvaAi2 !== 'none') {
        list.push({
          player_id: 'ai_2',
          seat_type: pvaAi2,
          name: `${t.game.aiMode.aiShortNames[pvaAi2]} #2`,
        });
      }
      return list;
    }
    const arena: SeatConfig[] = [
      {
        player_id: 'ai_seat_1',
        seat_type: arenaAi1,
        name: `${t.game.aiMode.aiShortNames[arenaAi1]} A`,
      },
      {
        player_id: 'ai_seat_2',
        seat_type: arenaAi2,
        name: `${t.game.aiMode.aiShortNames[arenaAi2]} B`,
      },
    ];
    if (arenaAi3 !== 'none') {
      arena.push({
        player_id: 'ai_seat_3',
        seat_type: arenaAi3,
        name: `${t.game.aiMode.aiShortNames[arenaAi3]} C`,
      });
    }
    return arena;
  }, [arenaAi1, arenaAi2, arenaAi3, playMode, pvaAi1, pvaAi2, t.game.aiMode.aiShortNames, t.game.tableStatus.humanBadge]);

  const settleIfNeeded = useCallback(
    (prev: PublicGameState | null, next: PublicGameState, metaList?: SeatMeta[]) => {
      if (prev?.phase !== 'settled' && next.phase === 'settled') {
        const meta = metaList ?? seatMeta;
        const humanSeat = meta.find((s) => s.seat_type === 'human');
        const trackPlayerId = humanSeat?.player_id ?? next.players[0]?.player_id;
        const primaryPlayer = next.players.find((p) => p.player_id === trackPlayerId) ?? next.players[0];

        let roundNet = 0;
        if (primaryPlayer) {
          for (const hand of primaryPlayer.hands) {
            if (hand.settlement) {
              roundNet += hand.settlement.net_profit;
            }
          }
        }
        setSessionProfit((p) => p + roundNet);
        setRoundsPlayed((r) => r + 1);

        if (playMode !== 'ai_vs_ai') {
          setCurrentBankroll((prevStack) => {
            const nextStack = Math.max(0, prevStack + roundNet);
            setPeakBankroll((prevPeak) => {
              const nextPeak = Math.max(prevPeak, nextStack);
              if (nextPeak > 0) {
                const dd = ((nextPeak - nextStack) / nextPeak) * 100;
                setMaxDrawdownPct((prevDd) => Math.max(prevDd, dd));
              }
              return nextPeak;
            });
            return nextStack;
          });
        }

        if (roundNet > 0) {
          playTone('win', muted);
        } else if (roundNet < 0) {
          playTone('bust', muted);
        }
      }
    },
    [muted, playMode, seatMeta],
  );

  const performInitTableRequest = useCallback(async () => {
    setLoading(true);
    setError(null);
    setLastFeedback(null);
    setAutoArenaRunning(false);
    autoArenaCancelledRef.current = true;
    setArenaSeatStats([]);
    setArenaTotalSimRounds(0);

    const seatConfigs = buildSeatConfigs();
    const playerIds = seatConfigs.map((s) => s.player_id);
    const hasHuman = seatConfigs.some((s) => s.seat_type === 'human');
    const safeInitialBet = hasHuman
      ? Math.min(betAmount, Math.max(10, currentBankroll > 0 ? currentBankroll : startingBankroll))
      : betAmount;

    try {
      const created = await createGameSession({
        player_ids: playerIds,
        seat_configs: seatConfigs,
        deal_mode: dealMode,
        num_decks: numDecks,
        penetration: 0.75,
        auto_reshuffle_shoe: true,
        stand_on_soft_17: standOnSoft17,
        blackjack_payout_ratio: 1.5,
        allow_double_after_split: true,
        split_by_value: true,
        dealer_peek_for_blackjack: true,
        initial_bet: !hasHuman || currentBankroll > 0 ? safeInitialBet : null,
      });

      setGameId(created.game_id);
      setSeatTokens(created.seat_tokens);
      setSeatMeta(created.seat_meta);
      setAiDecisionLog(created.ai_decision_log ?? []);
      setRoundNumber(created.round_number ?? 1);

      const defaultViewer = playerIds[0];
      setViewerPerspective(defaultViewer);

      let activeState = created.state;
      let activeHint = created.strategy_hint;
      if (playerIds.length > 1) {
        const viewRes = await fetchGameState(
          created.game_id,
          created.seat_tokens[defaultViewer],
          defaultViewer,
        );
        activeState = viewRes.state;
        activeHint = viewRes.strategy_hint;
      }

      setGameState(activeState);
      setStrategyHint(activeHint);
      settleIfNeeded(null, activeState, created.seat_meta);

      const dealtCount =
        activeState.dealer.cards.length +
        activeState.players.reduce(
          (sum, p) => sum + p.hands.reduce((hs, h) => hs + h.cards.length, 0),
          0,
        );
      triggerDealWindow(dealtCount);
      playTone('deal', muted);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.game.errors.initFailed);
    } finally {
      setLoading(false);
    }
  }, [
    betAmount,
    buildSeatConfigs,
    currentBankroll,
    dealMode,
    muted,
    numDecks,
    settleIfNeeded,
    standOnSoft17,
    startingBankroll,
    t.game.errors.initFailed,
    triggerDealWindow,
  ]);

  const executeDealNextRoundRequest = useCallback(async () => {
    if (!gameId) {
      await performInitTableRequest();
      return;
    }
    const tokenKey =
      viewerPerspective !== 'observer' && seatTokens[viewerPerspective]
        ? viewerPerspective
        : Object.keys(seatTokens)[0];
    const token = seatTokens[tokenKey];
    if (!token) return;

    setLoading(true);
    setError(null);
    setLastFeedback(null);
    setPeekCount(false);
    try {
      const prev = gameState;
      const res = await startNewRound(gameId, token, betAmount);
      setGameState(res.state);
      setStrategyHint(res.strategy_hint);
      setSeatMeta(res.seat_meta);
      setAiDecisionLog(res.ai_decision_log ?? []);
      setRoundNumber(res.round_number ?? roundNumber + 1);
      settleIfNeeded(prev, res.state, res.seat_meta);

      const dealtCount =
        res.state.dealer.cards.length +
        res.state.players.reduce(
          (sum, p) => sum + p.hands.reduce((hs, h) => hs + h.cards.length, 0),
          0,
        );
      triggerDealWindow(dealtCount);
      playTone('deal', muted);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.game.errors.dealFailed);
    } finally {
      setLoading(false);
    }
  }, [
    betAmount,
    gameId,
    gameState,
    muted,
    performInitTableRequest,
    roundNumber,
    seatTokens,
    settleIfNeeded,
    t.game.errors.dealFailed,
    triggerDealWindow,
    viewerPerspective,
  ]);

  const startVisualShuffle = useCallback(
    (kind: 'init' | 'next_round') => {
      if (isShuffling || isDealing || loading) return;
      pendingPostShuffleRef.current = kind;
      setIsShuffling(true);
    },
    [isDealing, isShuffling, loading],
  );

  const handleShuffleFinished = useCallback(() => {
    const action = pendingPostShuffleRef.current;
    pendingPostShuffleRef.current = null;
    setIsShuffling(false);
    if (action === 'init') {
      void performInitTableRequest();
    } else if (action === 'next_round') {
      void executeDealNextRoundRequest();
    }
  }, [executeDealNextRoundRequest, performInitTableRequest]);

  useEffect(() => {
    // Cancel any running shuffle/deal and re-init cleanly whenever table configuration changes
    pendingPostShuffleRef.current = 'init';
    setIsShuffling(true);
  }, [newTableSignal, playMode, pvaAi1, pvaAi2, arenaAi1, arenaAi2, arenaAi3, dealMode, numDecks, standOnSoft17]);

  const handleResetBankroll = (nextStarting: number = startingBankroll) => {
    setStartingBankroll(nextStarting);
    setCurrentBankroll(nextStarting);
    setPeakBankroll(nextStarting);
    setMaxDrawdownPct(0);
    setSessionProfit(0);
    setRoundsPlayed(0);
    setError(null);
    if (betAmount > nextStarting) {
      setBetAmount(10);
    }
  };

  const handlePerspectiveChange = async (nextPerspective: string) => {
    if (!gameId || isShuffling || isDealing || loading) return;
    setViewerPerspective(nextPerspective);
    setLoading(true);
    setError(null);
    try {
      const token = nextPerspective === 'observer' ? null : (seatTokens[nextPerspective] ?? null);
      const viewerParam = nextPerspective === 'observer' ? null : nextPerspective;
      const res = await fetchGameState(gameId, token, viewerParam);
      setGameState(res.state);
      setStrategyHint(res.strategy_hint);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.game.errors.switchFailed);
    } finally {
      setLoading(false);
    }
  };

  const handleDealNextRound = async () => {
    if (loading || isShuffling || isDealing) return;
    if (playMode !== 'ai_vs_ai') {
      if (currentBankroll <= 0) {
        setError(t.game.bankroll.bankruptBanner);
        return;
      }
      if (betAmount > currentBankroll) {
        setError(t.game.bankroll.insufficientError);
        return;
      }
    }
    if (gameState?.needs_reshuffle || !gameId) {
      startVisualShuffle(gameId ? 'next_round' : 'init');
      return;
    }
    await executeDealNextRoundRequest();
  };

  const recordDecisionFeedback = useCallback((fb: DecisionFeedback | null | undefined) => {
    if (!fb) return;
    setLastFeedback(fb);
    setTrainerStats((prev) => {
      const nextMistakes = fb.is_optimal
        ? prev.mistakes
        : [
            {
              id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              playerKey: fb.player_key,
              dealerUpcard: fb.dealer_upcard,
              chosenAction: fb.chosen_action,
              recommendedAction: fb.recommended_action,
              evLossPercent: fb.estimated_ev_loss_percent,
              playerCards: fb.player_cards,
            },
            ...prev.mistakes,
          ].slice(0, 12);

      return {
        totalDecisions: prev.totalDecisions + 1,
        correctDecisions: prev.correctDecisions + (fb.is_optimal ? 1 : 0),
        totalEvLossPercent: prev.totalEvLossPercent + fb.estimated_ev_loss_percent,
        mistakes: nextMistakes,
      };
    });
  }, []);

  const handleAction = useCallback(
    async (action: PlayerAction) => {
      if (
        !gameId ||
        !gameState ||
        gameState.phase !== 'player_turn' ||
        !gameState.active_player_id ||
        loading ||
        isShuffling ||
        isDealing
      ) {
        return;
      }
      const activePlayer = gameState.active_player_id;
      const activeMeta = seatMeta.find((s) => s.player_id === activePlayer);
      if (activeMeta && activeMeta.seat_type !== 'human') {
        return;
      }

      const token = seatTokens[activePlayer];
      if (!token) {
        setError(t.game.errors.missingToken);
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const prev = gameState;
        const res = await submitPlayerAction(gameId, token, action, activePlayer);

        if (guidanceMode === 'quiz' || res.decision_feedback) {
          recordDecisionFeedback(res.decision_feedback);
        }

        if (viewerPerspective !== activePlayer) {
          const viewToken = viewerPerspective === 'observer' ? null : (seatTokens[viewerPerspective] ?? null);
          const viewParam = viewerPerspective === 'observer' ? null : viewerPerspective;
          const projected = await fetchGameState(gameId, viewToken, viewParam);
          setGameState(projected.state);
          setStrategyHint(projected.strategy_hint);
          setSeatMeta(projected.seat_meta);
          setAiDecisionLog(projected.ai_decision_log ?? []);
          settleIfNeeded(prev, projected.state, projected.seat_meta);
        } else {
          setGameState(res.state);
          setStrategyHint(res.strategy_hint);
          setSeatMeta(res.seat_meta);
          setAiDecisionLog(res.ai_decision_log ?? []);
          settleIfNeeded(prev, res.state, res.seat_meta);
        }
        playTone('deal', muted);
      } catch (err) {
        setError(err instanceof Error ? err.message : t.game.errors.rejected);
      } finally {
        setLoading(false);
      }
    },
    [
      gameId,
      gameState,
      guidanceMode,
      isDealing,
      isShuffling,
      loading,
      muted,
      recordDecisionFeedback,
      seatMeta,
      seatTokens,
      settleIfNeeded,
      t.game.errors.missingToken,
      t.game.errors.rejected,
      viewerPerspective,
    ],
  );

  const handleStepAI = useCallback(async () => {
    if (
      !gameId ||
      !gameState ||
      gameState.phase !== 'player_turn' ||
      aiStepInFlightRef.current ||
      isShuffling ||
      isDealing
    ) {
      return;
    }
    const tokenKey =
      viewerPerspective !== 'observer' && seatTokens[viewerPerspective]
        ? viewerPerspective
        : Object.keys(seatTokens)[0];
    const token = seatTokens[tokenKey];
    if (!token) return;

    aiStepInFlightRef.current = true;
    setLoading(true);
    setError(null);
    try {
      const prev = gameState;
      const res = await stepAITurn(gameId, token);
      setGameState(res.state);
      setStrategyHint(res.strategy_hint);
      setSeatMeta(res.seat_meta);
      setAiDecisionLog(res.ai_decision_log ?? []);
      setRoundNumber(res.round_number ?? roundNumber);
      settleIfNeeded(prev, res.state, res.seat_meta);
      playTone('deal', muted);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.game.errors.aiStepFailed);
      setAutoArenaRunning(false);
      autoArenaCancelledRef.current = true;
    } finally {
      aiStepInFlightRef.current = false;
      setLoading(false);
    }
  }, [
    gameId,
    gameState,
    isDealing,
    isShuffling,
    muted,
    roundNumber,
    seatTokens,
    settleIfNeeded,
    t.game.errors.aiStepFailed,
    viewerPerspective,
  ]);

  const handleFastSimulateArena = async (numRounds: number) => {
    if (!gameId || loading || isShuffling || isDealing) return;
    setAutoArenaRunning(false);
    autoArenaCancelledRef.current = true;

    const tokenKey = Object.keys(seatTokens)[0];
    const token = seatTokens[tokenKey];
    if (!token) return;

    setLoading(true);
    setError(null);
    try {
      const res = await simulateAIvsAI(gameId, token, {
        num_rounds: numRounds,
        bet_amount: betAmount,
      });
      setGameState(res.state);
      setSeatMeta(res.seat_meta);
      setAiDecisionLog(res.ai_decision_log ?? []);
      setRoundNumber(res.round_number);
      setRoundsPlayed((r) => r + res.rounds_completed);
      setArenaTotalSimRounds((prev) => prev + res.rounds_completed);
      setArenaSeatStats(res.seat_stats);
      playTone('win', muted);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.game.errors.aiSimFailed);
    } finally {
      setLoading(false);
    }
  };

  const activePlayer = gameState?.active_player_id ?? null;
  const activeHandIdx = gameState?.active_hand_index ?? null;
  const activeSeatMeta = seatMeta.find((s) => s.player_id === activePlayer) ?? null;
  const isActiveSeatHuman = activeSeatMeta ? activeSeatMeta.seat_type === 'human' : true;
  const isActiveSeatAI =
    gameState?.phase === 'player_turn' && activeSeatMeta !== null && activeSeatMeta.seat_type !== 'human';

  // Auto-advance AI turns in Player vs AI mode once dealing settles
  useEffect(() => {
    if (
      playMode !== 'player_vs_ai' ||
      !isActiveSeatAI ||
      loading ||
      isShuffling ||
      isDealing
    ) {
      return;
    }
    const delay = prefersReducedMotion ? 160 : 560;
    const timer = window.setTimeout(() => {
      void handleStepAI();
    }, delay);
    return () => window.clearTimeout(timer);
  }, [handleStepAI, isActiveSeatAI, isDealing, isShuffling, loading, playMode, prefersReducedMotion]);

  // Auto-play loop in AI vs AI mode (with stop guard)
  useEffect(() => {
    if (!autoArenaRunning || playMode !== 'ai_vs_ai') {
      return;
    }
    if (loading || isShuffling || isDealing) {
      return;
    }
    autoArenaCancelledRef.current = false;

    if (gameState?.phase === 'player_turn') {
      const timer = window.setTimeout(() => {
        if (!autoArenaCancelledRef.current) {
          void handleStepAI();
        }
      }, prefersReducedMotion ? 140 : 420);
      return () => window.clearTimeout(timer);
    }

    if (gameState?.phase === 'settled' || gameState?.phase === 'not_started') {
      const timer = window.setTimeout(() => {
        if (!autoArenaCancelledRef.current) {
          void handleDealNextRound();
        }
      }, prefersReducedMotion ? 200 : 720);
      return () => window.clearTimeout(timer);
    }
  });

  const activeHand: PublicHandView | null =
    gameState && activePlayer && activeHandIdx !== null
      ? gameState.players.find((p) => p.player_id === activePlayer)?.hands[activeHandIdx] ?? null
      : null;

  const interactionLocked = loading || isShuffling || isDealing;
  const isHumanTurn = gameState?.phase === 'player_turn' && activeHand !== null && isActiveSeatHuman;
  const hasStackForExtraBet = activeHand ? currentBankroll >= activeHand.bet : true;
  const canDouble =
    isHumanTurn && activeHand !== null && canDoubleHand(activeHand, true) && hasStackForExtraBet;
  const canSplit =
    isHumanTurn && activeHand !== null && canSplitHand(activeHand, true) && hasStackForExtraBet;

  const runningCount = gameState?.running_count ?? 0;
  const trueCount = gameState?.true_count ?? 0;
  const decksLeftStr = Math.max(0.25, (gameState?.deck_remaining ?? 52) / 52).toFixed(1);
  const tcMultiplier = getSuggestedMultiplier(trueCount);
  const baseUnit = 25;
  const tcSuggestedBet = Math.min(
    Math.max(10, Math.floor(currentBankroll / 10) * 5 || 10),
    baseUnit * tcMultiplier,
  );
  const showCountNumbers = !hideCountForQuiz || peekCount;
  const accuracyPct =
    trainerStats.totalDecisions > 0
      ? (trainerStats.correctDecisions / trainerStats.totalDecisions) * 100
      : 100;

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) {
        return;
      }
      const key = event.key.toLowerCase();
      if (isHumanTurn && !interactionLocked) {
        if (key === 'h') void handleAction('hit');
        else if (key === 's') void handleAction('stand');
        else if (key === 'd' && canDouble) void handleAction('double_down');
        else if (key === 'p' && canSplit) void handleAction('split');
      } else if (
        gameState?.phase === 'settled' &&
        !interactionLocked &&
        playMode !== 'ai_vs_ai' &&
        key === ' '
      ) {
        event.preventDefault();
        void handleDealNextRound();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  const totalCardsInShoe = Math.max(52, (gameState?.num_decks ?? numDecks) * 52);
  const shoeRemaining = gameState?.deck_remaining ?? totalCardsInShoe;
  const shoeStackLayers = Math.max(1, Math.min(5, Math.ceil((shoeRemaining / totalCardsInShoe) * 5)));

  const statusText = isDealing
    ? t.game.tableStatus.phaseDealing
    : gameState?.phase === 'player_turn' && activeSeatMeta
      ? activeSeatMeta.seat_type === 'human'
        ? t.game.tableStatus.phasePlayerTurn(activeSeatMeta.name)
        : t.game.tableStatus.phaseAiThinking(activeSeatMeta.name)
      : gameState?.phase === 'settled'
        ? t.game.tableStatus.phaseSettled
        : t.game.tableStatus.phaseNotStarted;

  const hasAiSeats = playMode === 'player_vs_ai' || playMode === 'ai_vs_ai';
  const usesEvMaximizer = seatMeta.some((s) => s.seat_type === 'ev_maximizer');

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:gap-8">
      <section className="min-w-0 lg:col-span-8 flex flex-col gap-4">
        {/* Top Metadata Telemetry Strip (Zero-Pill Unboxed Typography) */}
        <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[#DDD5C4] pb-3 text-xs text-slate-600 sm:gap-4 sm:text-sm dark:border-[#1E352B] dark:text-slate-300">
          <div className="flex flex-wrap items-center gap-2 sm:gap-3 tabular-nums">
            <span className="font-medium text-slate-900 dark:text-slate-100">
              {numDecks === 1 ? t.game.deckSingle : t.game.deckMulti(numDecks)}
            </span>
            <span aria-hidden="true">·</span>
            <span>{standOnSoft17 ? t.game.s17Badge : t.game.h17Badge}</span>
            <span aria-hidden="true">·</span>
            <span>{dealMode === 'face_up' ? t.game.faceUpBadge : t.game.faceDownBadge}</span>
            {gameState && (
              <>
                <span aria-hidden="true">·</span>
                <span className="font-mono text-xs text-slate-700 dark:text-slate-300">
                  {t.game.cardsLeft(gameState.deck_remaining)}
                </span>
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-3 font-mono text-xs tabular-nums sm:gap-4 sm:text-sm">
            <span className="text-slate-500 dark:text-slate-400">{t.game.rounds(roundsPlayed)}</span>
            {playMode !== 'ai_vs_ai' && (
              <>
                <span className="text-slate-800 dark:text-slate-200">
                  {t.game.bankroll.currentLabel}: <strong>${currentBankroll.toLocaleString()}</strong>
                </span>
                <span
                  className={
                    sessionProfit >= 0
                      ? 'font-semibold text-emerald-700 dark:text-emerald-400'
                      : 'font-semibold text-[#C81E2B] dark:text-rose-400'
                  }
                >
                  {t.game.sessionNet}
                  {sessionProfit >= 0
                    ? `+$${sessionProfit.toFixed(0)}`
                    : `-$${Math.abs(sessionProfit).toFixed(0)}`}
                </span>
              </>
            )}
          </div>
        </div>

        {/* 2.5D Perspective Tabletop Stage */}
        <div className="table-25d-stage relative py-1">
          <div className="table-25d-rim relative rounded-[24px] p-2 sm:rounded-[72px_72px_110px_110px/38px_38px_64px_64px] sm:p-4">
            <div className="table-25d-felt-well felt-surface relative flex min-h-[400px] flex-col justify-between overflow-hidden rounded-[18px] p-4 text-white sm:min-h-[540px] sm:rounded-[60px_60px_96px_96px/30px_30px_54px_54px] sm:p-8">
              {/* Decorative Gold Felt Inlay Arc SVG (subtle structural line, zero text obstruction) */}
              <svg
                aria-hidden="true"
                viewBox="0 0 800 420"
                preserveAspectRatio="none"
                className="pointer-events-none absolute inset-0 h-full w-full opacity-35"
              >
                <path
                  d="M 90 120 Q 400 285 710 120"
                  fill="none"
                  stroke="#d4af37"
                  strokeWidth="1.4"
                  strokeDasharray="6 6"
                />
                <path
                  d="M 135 160 Q 400 315 665 160"
                  fill="none"
                  stroke="#d4af37"
                  strokeWidth="0.9"
                />
              </svg>

              {/* Upper-Right Visual Card Shoe Stack */}
              <div className="pointer-events-none absolute right-5 top-5 hidden flex-col items-center gap-1 sm:flex">
                <div className="relative h-14 w-10">
                  {Array.from({ length: shoeStackLayers }).map((_, layerIdx) => (
                    <div
                      key={layerIdx}
                      style={{
                        transform: `translate(${-layerIdx * 1.5}px, ${-layerIdx * 2}px)`,
                      }}
                      className="absolute inset-0 rounded border border-amber-300/45 bg-gradient-to-br from-[#0e4429] to-[#062013] shadow-sm"
                    />
                  ))}
                </div>
                <span className="font-mono text-[10px] tracking-tight text-amber-200/85 tabular-nums">
                  {t.game.tableStatus.shoeLabel}: {shoeRemaining}
                </span>
                {gameState?.needs_reshuffle && (
                  <span className="font-mono text-[10px] text-[#EAD07A]">
                    {t.game.tableStatus.reshufflePending}
                  </span>
                )}
              </div>

              {/* Shuffle Animation Overlay (pure visual, strictly locks requests) */}
              <ShuffleAnimation
                active={isShuffling}
                numDecks={numDecks}
                onComplete={handleShuffleFinished}
                onSkip={handleShuffleFinished}
              />

              {/* Top Zone: Dealer */}
              <div className="relative z-10 flex flex-col items-center gap-3">
                <div className="flex items-center gap-3 text-xs font-medium tracking-wide text-emerald-100/95">
                  <span>{t.game.dealerLabel}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">
                    {gameState?.dealer.hole_card_revealed
                      ? `${t.game.dealerTotalPrefix}${gameState.dealer.total ?? 0}${
                          gameState.dealer.is_bust
                            ? t.game.dealerBust
                            : gameState.dealer.is_natural_blackjack
                              ? t.game.dealerNaturalBj
                              : gameState.dealer.is_soft
                                ? t.game.dealerSoft
                                : ''
                        }`
                      : t.game.dealerShowing(gameState?.dealer.visible_total ?? 0)}
                  </span>
                </div>

                <div className="flex min-h-[108px] items-center justify-center pl-4 sm:min-h-[120px]">
                  {gameState?.dealer.cards.map((card, idx) => (
                    <PlayingCard
                      key={`dealer-${dealEpoch}-${idx}`}
                      card={card}
                      index={idx}
                      totalCards={gameState.dealer.cards.length}
                      dealOrder={idx * 2 + 1}
                      animateDeal={idx < 2 || dealEpoch > 0}
                    />
                  ))}
                </div>
              </div>

              {/* Central Tabletop Information Strip */}
              <div className="relative z-10 my-4 border-y border-amber-200/20 bg-black/20 px-4 py-2.5 text-center backdrop-blur-[1px]">
                <p className="font-display text-xs tracking-wide text-amber-200/95 sm:text-sm">
                  {t.game.tableBanner(standOnSoft17)}
                </p>
                <div className="mt-1 flex flex-wrap items-center justify-center gap-2.5 font-mono text-[11px] text-emerald-100/90 tabular-nums">
                  <span>{t.game.tableStatus.roundTag(roundNumber)}</span>
                  <span aria-hidden="true">·</span>
                  <span className={isActiveSeatAI ? 'font-semibold text-[#EAD07A]' : ''}>
                    {statusText}
                  </span>
                </div>
              </div>

              {/* Bottom Zone: Player & AI Seats */}
              <div
                className={`relative z-10 grid gap-5 ${
                  gameState && gameState.players.length >= 3
                    ? 'grid-cols-1 md:grid-cols-3'
                    : gameState && gameState.players.length === 2
                      ? 'grid-cols-1 md:grid-cols-2'
                      : 'grid-cols-1'
                }`}
              >
                {gameState?.players.map((player) => {
                  const isViewer = gameState.viewer_id === player.player_id;
                  const meta = seatMeta.find((s) => s.player_id === player.player_id);
                  const seatLabel = meta?.name ?? player.player_id;
                  const isAiSeat = meta !== undefined && meta.seat_type !== 'human';

                  return (
                    <div key={player.player_id} className="flex flex-col items-center gap-2.5">
                      <div className="flex flex-wrap items-center justify-center gap-2 text-xs font-medium text-emerald-100/95">
                        {isAiSeat && <Bot className="h-3.5 w-3.5 text-[#EAD07A]" aria-hidden="true" />}
                        <span className="font-semibold tracking-tight">{seatLabel}</span>
                        {meta && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono text-[11px] text-emerald-200/80">
                              {isAiSeat
                                ? t.game.aiMode.aiShortNames[meta.seat_type as AIType]
                                : t.game.tableStatus.humanBadge}
                            </span>
                          </>
                        )}
                        {dealMode === 'face_down' && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>{isViewer ? t.game.authorizedView : t.game.maskedByApi}</span>
                          </>
                        )}
                        {gameState.active_player_id === player.player_id &&
                          gameState.phase === 'player_turn' && (
                            <>
                              <span aria-hidden="true">·</span>
                              <span className="font-semibold text-[#EAD07A]">{t.game.activeTurn}</span>
                            </>
                          )}
                      </div>

                      <div className="flex flex-wrap items-start justify-center gap-4">
                        {player.hands.map((hand, handIndex) => {
                          const isActiveHand =
                            gameState.phase === 'player_turn' &&
                            gameState.active_player_id === player.player_id &&
                            gameState.active_hand_index === handIndex;

                          return (
                            <div
                              key={`${player.player_id}-hand-${handIndex}`}
                              className={`flex flex-col items-center gap-2 rounded-xl px-3.5 py-2.5 transition-colors ${
                                isActiveHand
                                  ? 'bg-white/12 ring-1 ring-amber-300/85 shadow-[0_0_24px_rgba(251,191,36,0.18)]'
                                  : 'bg-black/20'
                              }`}
                            >
                              <div className="flex items-center pl-4">
                                {hand.cards.map((card, cardIdx) => (
                                  <PlayingCard
                                    key={`${player.player_id}-${handIndex}-${dealEpoch}-${cardIdx}`}
                                    card={card}
                                    index={cardIdx}
                                    totalCards={hand.cards.length}
                                    dealOrder={cardIdx * 2}
                                    animateDeal={cardIdx < 2 || dealEpoch > 0}
                                  />
                                ))}
                              </div>

                              <div className="flex flex-wrap items-center justify-center gap-2 font-mono text-xs tabular-nums text-emerald-50">
                                <span>
                                  {hand.total !== null
                                    ? t.game.handTotal(hand.total, Boolean(hand.is_soft))
                                    : t.game.cardsHidden}
                                </span>
                                <span aria-hidden="true">·</span>
                                <span>
                                  {t.game.betPrefix}${hand.bet.toFixed(0)}
                                </span>
                                {hand.is_doubled && (
                                  <>
                                    <span aria-hidden="true">·</span>
                                    <span className="text-[#EAD07A]">{t.game.doubled}</span>
                                  </>
                                )}
                              </div>

                              {hand.settlement && (
                                <div
                                  className={`font-mono text-xs font-semibold tracking-wide tabular-nums ${outcomeToneClass(
                                    hand.settlement.outcome,
                                  )}`}
                                >
                                  {formatOutcomeLabel(hand.settlement.outcome, locale)} (
                                  {hand.settlement.net_profit >= 0
                                    ? `+$${hand.settlement.net_profit.toFixed(0)}`
                                    : `-$${Math.abs(hand.settlement.net_profit).toFixed(0)}`}
                                  )
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>

        {/* Hi-Lo Live Card Counting HUD */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] px-4 py-3 text-xs dark:border-[#1E352B] dark:bg-[#0B1612]">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5 font-semibold text-slate-900 dark:text-slate-100">
              <TrendingUp className="h-4 w-4 text-emerald-700 dark:text-emerald-400" aria-hidden="true" />
              {t.game.counting.title}
            </span>
            <span className="hidden text-slate-400 sm:inline">|</span>
            <span className="font-mono text-slate-500 dark:text-slate-400">{t.game.counting.tagLegend}</span>
          </div>

          <div className="flex flex-wrap items-center gap-3 font-mono tabular-nums">
            <span className="text-slate-600 dark:text-slate-300">
              {t.game.counting.runningCount}:{' '}
              <strong className="text-slate-900 dark:text-slate-50">
                {showCountNumbers ? (runningCount > 0 ? `+${runningCount}` : runningCount) : '••'}
              </strong>
            </span>
            <span className="text-slate-600 dark:text-slate-300">
              {t.game.counting.trueCount}:{' '}
              <strong
                className={
                  !showCountNumbers
                    ? 'text-slate-900 dark:text-slate-50'
                    : trueCount >= 1
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : trueCount <= -1
                        ? 'text-rose-600 dark:text-rose-400'
                        : 'text-slate-900 dark:text-slate-50'
                }
              >
                {showCountNumbers ? (trueCount > 0 ? `+${trueCount.toFixed(1)}` : trueCount.toFixed(1)) : '••'}
              </strong>
            </span>
            <span className="text-slate-500 dark:text-slate-400">
              {t.game.counting.decksRem(decksLeftStr)}
            </span>

            {showCountNumbers && playMode !== 'ai_vs_ai' && (
              <button
                type="button"
                disabled={isHumanTurn || interactionLocked || currentBankroll < tcSuggestedBet}
                onClick={() => setBetAmount(tcSuggestedBet)}
                className="min-h-[36px] rounded-md bg-emerald-50 px-2.5 py-1 font-sans text-xs font-medium text-emerald-800 transition-colors hover:bg-emerald-100 disabled:opacity-50 dark:bg-emerald-950/60 dark:text-emerald-300 dark:hover:bg-emerald-950 whitespace-nowrap shrink-0"
              >
                {t.game.counting.suggestedBet(tcMultiplier, tcSuggestedBet)}
              </button>
            )}

            {hideCountForQuiz && (
              <button
                type="button"
                onClick={() => setPeekCount((p) => !p)}
                className="inline-flex min-h-[36px] items-center gap-1 rounded-md border border-[#DDD5C4] px-2.5 py-1 font-sans text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-[#264236] dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap"
              >
                {peekCount ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                {peekCount ? t.game.counting.hideAgain : t.game.counting.revealTemp}
              </button>
            )}

            <button
              type="button"
              onClick={() => {
                setHideCountForQuiz((v) => !v);
                setPeekCount(false);
              }}
              className={`min-h-[36px] rounded-md px-2.5 py-1 font-sans text-xs font-medium transition-colors whitespace-nowrap ${
                hideCountForQuiz
                  ? 'bg-amber-100 text-amber-900 dark:bg-amber-950/70 dark:text-amber-300'
                  : 'bg-[#E8E1D3] text-slate-700 hover:bg-slate-200 dark:bg-[#142720] dark:text-slate-300 dark:hover:bg-slate-700'
              }`}
            >
              {hideCountForQuiz ? t.game.counting.quizHideCount : t.game.counting.showCount}
            </button>
          </div>
        </div>

        {/* Assist Hint OR Trainer Quiz Instant Feedback */}
        {guidanceMode === 'assist' && strategyHint && isHumanTurn && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] px-4 py-3 text-sm dark:border-[#1E352B] dark:bg-[#0B1612]">
            <div className="flex items-center gap-2.5 text-slate-800 dark:text-slate-200">
              <Lightbulb className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden="true" />
              <span>
                {t.game.hintPrefix}
                <strong className="font-semibold uppercase text-emerald-800 dark:text-emerald-400">
                  {formatActionName(strategyHint.recommended_action, locale)}
                </strong>
                {' · '}
                <span className="text-slate-600 dark:text-slate-300">
                  {formatLocalizedRationale(
                    strategyHint.hand_category,
                    strategyHint.player_key,
                    strategyHint.dealer_upcard,
                    strategyHint.recommended_action,
                    strategyHint.rationale,
                    locale,
                  )}
                </span>
              </span>
            </div>
            <span className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
              {formatStrategyKeyLabel(strategyHint.player_key, locale)} {t.game.hintVs}{' '}
              {strategyHint.dealer_upcard}
            </span>
          </div>
        )}

        {guidanceMode === 'quiz' && lastFeedback && (
          <div
            className={`flex flex-wrap items-center justify-between gap-3 rounded-xl border px-4 py-3 text-sm ${
              lastFeedback.is_optimal
                ? 'border-emerald-200 bg-emerald-50/70 text-emerald-950 dark:border-emerald-900/60 dark:bg-emerald-950/40 dark:text-emerald-100'
                : 'border-rose-200 bg-rose-50/80 text-rose-950 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-100'
            }`}
          >
            <div className="flex items-center gap-2.5">
              {lastFeedback.is_optimal ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-700 dark:text-emerald-400" aria-hidden="true" />
              ) : (
                <XCircle className="h-4 w-4 shrink-0 text-rose-600 dark:text-rose-400" aria-hidden="true" />
              )}
              <div>
                <p className="font-semibold">
                  {lastFeedback.is_optimal
                    ? t.game.trainer.correctTitle
                    : t.game.trainer.mistakeTitle(
                        formatActionName(lastFeedback.chosen_action, locale),
                        formatActionName(lastFeedback.recommended_action, locale),
                        lastFeedback.estimated_ev_loss_percent,
                      )}
                </p>
                <p className="mt-0.5 text-xs opacity-85">
                  {formatLocalizedRationale(
                    lastFeedback.hand_category,
                    lastFeedback.player_key,
                    lastFeedback.dealer_upcard,
                    lastFeedback.recommended_action,
                    lastFeedback.rationale,
                    locale,
                  )}
                </p>
              </div>
            </div>

            {!lastFeedback.is_optimal &&
              onInspectSpot &&
              lastFeedback.player_cards.length === 2 &&
              VALID_RANKS.has(lastFeedback.player_cards[0] as Rank) &&
              VALID_RANKS.has(lastFeedback.player_cards[1] as Rank) &&
              VALID_RANKS.has(lastFeedback.dealer_upcard as Rank) && (
                <button
                  type="button"
                  onClick={() =>
                    onInspectSpot(
                      lastFeedback.player_cards[0] as Rank,
                      lastFeedback.player_cards[1] as Rank,
                      lastFeedback.dealer_upcard as Rank,
                    )
                  }
                  className="rounded-md border border-rose-300 bg-[#FBF9F4] px-3 py-1 text-xs font-semibold text-rose-800 hover:bg-rose-50 dark:border-rose-800 dark:bg-[#0B1612] dark:text-rose-300 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
                >
                  {t.game.trainer.inspectSpot}
                </button>
              )}
          </div>
        )}

        {playMode !== 'ai_vs_ai' && currentBankroll <= 0 && gameState?.phase !== 'player_turn' && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#D4AF37] bg-amber-50 px-4 py-3 text-sm text-amber-950 dark:border-amber-800/70 dark:bg-amber-950/50 dark:text-amber-100"
          >
            <span className="inline-flex items-center gap-2 font-medium">
              <ShieldAlert className="h-4 w-4 shrink-0" aria-hidden="true" />
              {t.game.bankroll.bankruptBanner}
            </span>
            <button
              type="button"
              onClick={() => handleResetBankroll(startingBankroll)}
              className="rounded-lg bg-amber-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-800 whitespace-nowrap"
            >
              {t.game.bankroll.resetBtn}
            </button>
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900/60 dark:bg-red-950/50 dark:text-rose-200"
          >
            {error}
          </div>
        )}

        {/* Action Bar: Human Actions OR AI vs AI Arena Controls */}
        {playMode === 'ai_vs_ai' ? (
          <div className="flex flex-col gap-4 rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 dark:border-[#1E352B] dark:bg-[#0B1612]">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <span className="inline-flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
                <Bot className="h-4 w-4 text-emerald-700 dark:text-emerald-400" aria-hidden="true" />
                {t.game.aiMode.arenaTitle}
              </span>

              <div className="grid w-full grid-cols-2 gap-2 sm:flex sm:w-auto sm:flex-wrap sm:items-center">
                <button
                  type="button"
                  disabled={!isActiveSeatAI || interactionLocked || autoArenaRunning}
                  onClick={() => void handleStepAI()}
                  className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-[#FBF9F4] px-3.5 py-2 text-xs font-semibold text-slate-800 transition-transform active:scale-[0.98] hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-45 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:hover:bg-slate-700 whitespace-nowrap"
                >
                  <StepForward className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{t.game.aiMode.stepBtn}</span>
                </button>

                {!autoArenaRunning ? (
                  <button
                    type="button"
                    disabled={isShuffling || isDealing}
                    onClick={() => {
                      autoArenaCancelledRef.current = false;
                      setAutoArenaRunning(true);
                    }}
                    className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-lg bg-[#0B3D2E] px-4 py-2 text-xs font-semibold text-white transition-transform active:scale-[0.98] hover:bg-[#082E22] disabled:opacity-45 dark:bg-[#135A44] dark:hover:bg-[#186E53] whitespace-nowrap"
                  >
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{t.game.aiMode.autoPlayBtn}</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => {
                      autoArenaCancelledRef.current = true;
                      setAutoArenaRunning(false);
                    }}
                    className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-lg bg-rose-700 px-4 py-2 text-xs font-semibold text-white transition-transform active:scale-[0.98] hover:bg-rose-800 whitespace-nowrap"
                  >
                    <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{t.game.aiMode.stopAutoBtn}</span>
                  </button>
                )}

                <button
                  type="button"
                  disabled={interactionLocked || autoArenaRunning}
                  onClick={() => void handleFastSimulateArena(50)}
                  className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-lg bg-amber-600 px-3.5 py-2 text-xs font-semibold text-white transition-transform active:scale-[0.98] hover:bg-amber-700 disabled:opacity-45 whitespace-nowrap"
                >
                  <FastForward className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{t.game.aiMode.fastSim50Btn}</span>
                </button>

                <button
                  type="button"
                  disabled={interactionLocked || autoArenaRunning}
                  onClick={() => void handleFastSimulateArena(200)}
                  className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white transition-transform active:scale-[0.98] hover:bg-slate-800 disabled:opacity-45 dark:bg-slate-100 dark:text-slate-950 dark:hover:bg-white whitespace-nowrap"
                >
                  <FastForward className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{t.game.aiMode.fastSim200Btn}</span>
                </button>
              </div>
            </div>

            {arenaSeatStats.length > 0 && (
              <div className="border-t border-slate-100 pt-3 dark:border-[#1E352B]">
                <p className="mb-2 text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.game.aiMode.arenaSummaryTitle(arenaTotalSimRounds)}
                </p>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  {arenaSeatStats.map((st) => (
                    <div
                      key={st.player_id}
                      className="rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-3 py-2.5 text-xs dark:border-[#1E352B] dark:bg-slate-800/60"
                    >
                      <p className="font-semibold text-slate-900 dark:text-slate-100">{st.ai_name}</p>
                      <div className="mt-1.5 flex items-baseline justify-between font-mono tabular-nums">
                        <span className="text-slate-500 dark:text-slate-400">
                          Win {(st.win_rate * 100).toFixed(1)}%
                        </span>
                        <span
                          className={`font-semibold ${
                            st.avg_ev_percent >= 0
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-rose-600 dark:text-rose-400'
                          }`}
                        >
                          EV {st.avg_ev_percent >= 0 ? `+${st.avg_ev_percent.toFixed(2)}%` : `${st.avg_ev_percent.toFixed(2)}%`}
                        </span>
                      </div>
                      <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                        Net {st.net_profit >= 0 ? `+$${st.net_profit.toFixed(0)}` : `-$${Math.abs(st.net_profit).toFixed(0)}`} · SD {st.std_dev_percent.toFixed(1)}%
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="flex flex-col gap-3 rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between sm:gap-4 dark:border-[#1E352B] dark:bg-[#0B1612]">
            <div className="grid w-full grid-cols-2 gap-2 sm:flex sm:w-auto sm:flex-wrap sm:items-center">
              <button
                type="button"
                disabled={!isHumanTurn || interactionLocked}
                onClick={() => void handleAction('hit')}
                className="min-h-[48px] rounded-lg bg-[#0B3D2E] px-4 py-2 text-sm font-semibold text-white transition-transform active:scale-[0.98] hover:bg-[#082E22] disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400 dark:bg-[#135A44] dark:hover:bg-[#186E53] dark:disabled:bg-slate-800 dark:disabled:text-slate-600 sm:min-h-[44px] sm:px-5 whitespace-nowrap shrink-0"
              >
                {t.game.actions.hit}
              </button>
              <button
                type="button"
                disabled={!isHumanTurn || interactionLocked}
                onClick={() => void handleAction('stand')}
                className="min-h-[48px] rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white transition-transform active:scale-[0.98] hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400 dark:bg-slate-100 dark:text-slate-950 dark:hover:bg-white dark:disabled:bg-slate-800 dark:disabled:text-slate-600 sm:min-h-[44px] sm:px-5 whitespace-nowrap shrink-0"
              >
                {t.game.actions.stand}
              </button>
              <button
                type="button"
                disabled={!canDouble || interactionLocked}
                onClick={() => void handleAction('double_down')}
                className="min-h-[48px] rounded-lg border border-slate-300 bg-[#FBF9F4] px-4 py-2 text-sm font-semibold text-slate-800 transition-transform active:scale-[0.98] hover:bg-slate-50 disabled:cursor-not-allowed disabled:border-slate-200 disabled:text-slate-400 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:hover:bg-slate-700 dark:disabled:border-slate-800 dark:disabled:bg-slate-900 dark:disabled:text-slate-600 sm:min-h-[44px] whitespace-nowrap shrink-0"
              >
                {t.game.actions.doubleDown}
              </button>
              <button
                type="button"
                disabled={!canSplit || interactionLocked}
                onClick={() => void handleAction('split')}
                className="min-h-[48px] rounded-lg border border-slate-300 bg-[#FBF9F4] px-4 py-2 text-sm font-semibold text-slate-800 transition-transform active:scale-[0.98] hover:bg-slate-50 disabled:cursor-not-allowed disabled:border-slate-200 disabled:text-slate-400 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:hover:bg-slate-700 dark:disabled:border-slate-800 dark:disabled:bg-slate-900 dark:disabled:text-slate-600 sm:min-h-[44px] whitespace-nowrap shrink-0"
              >
                {t.game.actions.split}
              </button>
            </div>

            <div className="flex w-full flex-col gap-2.5 sm:w-auto sm:flex-row sm:flex-wrap sm:items-center sm:gap-3">
              <div className="no-scrollbar grid grid-cols-5 gap-1 rounded-lg bg-[#E8E1D3] p-1 sm:flex sm:items-center dark:bg-slate-800/90">
                {BET_PRESETS.map((amt) => (
                  <button
                    key={amt}
                    type="button"
                    disabled={gameState?.phase === 'player_turn' || interactionLocked || amt > currentBankroll}
                    onClick={() => setBetAmount(amt)}
                    className={`min-h-[38px] rounded-md px-2 py-1.5 font-mono text-xs font-medium tabular-nums transition-colors sm:px-2.5 whitespace-nowrap shrink-0 ${
                      betAmount === amt
                        ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                    } disabled:opacity-40`}
                  >
                    ${amt}
                  </button>
                ))}
              </div>

              <button
                type="button"
                disabled={gameState?.phase === 'player_turn' || interactionLocked || currentBankroll <= 0}
                onClick={() => void handleDealNextRound()}
                className="min-h-[48px] w-full rounded-lg bg-amber-600 px-5 py-2 text-sm font-semibold text-white transition-transform active:scale-[0.98] hover:bg-amber-700 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400 dark:bg-amber-600 dark:hover:bg-amber-500 dark:disabled:bg-slate-800 dark:disabled:text-slate-600 sm:min-h-[44px] sm:w-auto whitespace-nowrap shrink-0"
              >
                {gameState?.phase === 'settled' ? t.game.actions.dealNextRound : t.game.actions.dealRound}
              </button>
            </div>
          </div>
        )}

        {/* AI Decision & Rationale Audit Log (shown in Player vs AI & AI vs AI) */}
        {(hasAiSeats || aiDecisionLog.length > 0) && (
          <div className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-5 dark:border-[#1E352B] dark:bg-[#0B1612]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3 dark:border-[#1E352B]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                {t.game.aiMode.logTitle}
              </h3>
              <span className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                {aiDecisionLog.length}
              </span>
            </div>

            {usesEvMaximizer && (
              <p className="mt-2.5 text-xs leading-relaxed text-amber-800 dark:text-amber-300">
                {t.game.aiMode.approxNote}
              </p>
            )}

            {aiDecisionLog.length === 0 ? (
              <p className="mt-3 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                {t.game.aiMode.logEmpty}
              </p>
            ) : (
              <div className="mt-3 max-h-72 overflow-x-auto overflow-y-auto">
                <table className="w-full min-w-[680px] text-left text-xs">
                  <thead className="border-b border-[#DDD5C4] text-slate-500 dark:border-[#1E352B] dark:text-slate-400">
                    <tr>
                      <th className="py-2 pr-3 font-medium">{t.game.aiMode.logCols.round}</th>
                      <th className="py-2 pr-3 font-medium">{t.game.aiMode.logCols.ai}</th>
                      <th className="py-2 pr-3 font-medium">{t.game.aiMode.logCols.hand}</th>
                      <th className="py-2 pr-3 font-medium">{t.game.aiMode.logCols.upcard}</th>
                      <th className="py-2 pr-3 font-medium">{t.game.aiMode.logCols.legal}</th>
                      <th className="py-2 pr-3 font-medium">{t.game.aiMode.logCols.chosen}</th>
                      <th className="py-2 pr-3 font-medium">{t.game.aiMode.logCols.rationale}</th>
                      <th className="py-2 font-medium">{t.game.aiMode.logCols.result}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                    {[...aiDecisionLog].reverse().slice(0, 25).map((rec, idx) => (
                      <tr key={`${rec.round_number}-${rec.player_id}-${rec.hand_index}-${idx}`}>
                        <td className="py-2 pr-3 font-mono tabular-nums text-slate-500 dark:text-slate-400">
                          #{rec.round_number}
                        </td>
                        <td className="py-2 pr-3 font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                          {rec.ai_name}
                        </td>
                        <td className="py-2 pr-3 font-mono tabular-nums text-slate-700 dark:text-slate-300 whitespace-nowrap">
                          [{rec.hand_cards.join(', ')}] ({rec.hand_total}
                          {rec.hand_is_soft ? 's' : ''})
                        </td>
                        <td className="py-2 pr-3 font-mono tabular-nums text-slate-700 dark:text-slate-300">
                          {rec.dealer_upcard}
                        </td>
                        <td className="py-2 pr-3 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                          {rec.legal_actions.map((a) => formatActionName(a, locale)).join(' / ')}
                        </td>
                        <td className="py-2 pr-3 font-semibold text-emerald-800 dark:text-emerald-400 whitespace-nowrap">
                          {formatActionName(rec.chosen_action, locale)}
                        </td>
                        <td className="py-2 pr-3 text-[11px] leading-snug text-slate-600 dark:text-slate-300 max-w-xs">
                          {rec.rationale}
                        </td>
                        <td className="py-2 font-mono text-[11px] tabular-nums whitespace-nowrap">
                          {rec.outcome ? (
                            <span
                              className={
                                (rec.net_profit ?? 0) > 0
                                  ? 'text-emerald-700 dark:text-emerald-400'
                                  : (rec.net_profit ?? 0) < 0
                                    ? 'text-rose-600 dark:text-rose-400'
                                    : 'text-slate-500 dark:text-slate-400'
                              }
                            >
                              {rec.outcome} (
                              {(rec.net_profit ?? 0) >= 0
                                ? `+$${(rec.net_profit ?? 0).toFixed(0)}`
                                : `-$${Math.abs(rec.net_profit ?? 0).toFixed(0)}`}
                              )
                            </span>
                          ) : (
                            <span className="text-slate-400">—</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>

      <aside className="min-w-0 lg:col-span-4 flex flex-col gap-6">
        {/* Table Play Mode & AI Opponents Configuration */}
        <div className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:p-6 dark:border-[#1E352B] dark:bg-[#0B1612]">
          <h2 className="border-b border-slate-100 pb-3 font-display text-lg font-semibold text-slate-900 dark:border-[#1E352B] dark:text-slate-50">
            {t.game.aiMode.modeTitle}
          </h2>

          <div className="mt-4 grid grid-cols-2 gap-1.5 rounded-lg bg-[#E8E1D3] p-1 dark:bg-slate-800/90">
            {(
              [
                ['solo', t.game.aiMode.soloBtn],
                ['dual', t.game.aiMode.dualBtn],
                ['player_vs_ai', t.game.aiMode.playerVsAiBtn],
                ['ai_vs_ai', t.game.aiMode.aiVsAiBtn],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                disabled={isShuffling || loading}
                onClick={() => setPlayMode(mode)}
                className={`min-h-[40px] rounded-md px-2 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  playMode === mode
                    ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {playMode === 'player_vs_ai' && (
            <div className="mt-4 flex flex-col gap-3 text-xs">
              <div>
                <label className="mb-1 block font-medium text-slate-600 dark:text-slate-400">
                  {t.game.aiMode.opponent1Label}
                </label>
                <select
                  value={pvaAi1}
                  onChange={(e) => setPvaAi1(e.target.value as AIType)}
                  className="w-full rounded-lg border border-slate-300 bg-[#FBF9F4] px-3 py-2 text-xs text-slate-900 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100"
                >
                  <option value="basic_strategy">{t.game.aiMode.aiTypes.basic_strategy}</option>
                  <option value="ev_maximizer">{t.game.aiMode.aiTypes.ev_maximizer}</option>
                  <option value="random">{t.game.aiMode.aiTypes.random}</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-600 dark:text-slate-400">
                  {t.game.aiMode.opponent2Label}
                </label>
                <select
                  value={pvaAi2}
                  onChange={(e) => setPvaAi2(e.target.value as AIType | 'none')}
                  className="w-full rounded-lg border border-slate-300 bg-[#FBF9F4] px-3 py-2 text-xs text-slate-900 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100"
                >
                  <option value="none">{t.game.aiMode.noneSeat}</option>
                  <option value="basic_strategy">{t.game.aiMode.aiTypes.basic_strategy}</option>
                  <option value="ev_maximizer">{t.game.aiMode.aiTypes.ev_maximizer}</option>
                  <option value="random">{t.game.aiMode.aiTypes.random}</option>
                </select>
              </div>
            </div>
          )}

          {playMode === 'ai_vs_ai' && (
            <div className="mt-4 flex flex-col gap-3 text-xs">
              <div>
                <label className="mb-1 block font-medium text-slate-600 dark:text-slate-400">
                  {t.game.aiMode.seatALabel}
                </label>
                <select
                  value={arenaAi1}
                  onChange={(e) => setArenaAi1(e.target.value as AIType)}
                  className="w-full rounded-lg border border-slate-300 bg-[#FBF9F4] px-3 py-2 text-xs text-slate-900 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100"
                >
                  <option value="basic_strategy">{t.game.aiMode.aiTypes.basic_strategy}</option>
                  <option value="ev_maximizer">{t.game.aiMode.aiTypes.ev_maximizer}</option>
                  <option value="random">{t.game.aiMode.aiTypes.random}</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-600 dark:text-slate-400">
                  {t.game.aiMode.seatBLabel}
                </label>
                <select
                  value={arenaAi2}
                  onChange={(e) => setArenaAi2(e.target.value as AIType)}
                  className="w-full rounded-lg border border-slate-300 bg-[#FBF9F4] px-3 py-2 text-xs text-slate-900 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100"
                >
                  <option value="basic_strategy">{t.game.aiMode.aiTypes.basic_strategy}</option>
                  <option value="ev_maximizer">{t.game.aiMode.aiTypes.ev_maximizer}</option>
                  <option value="random">{t.game.aiMode.aiTypes.random}</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-600 dark:text-slate-400">
                  {t.game.aiMode.seatCLabel}
                </label>
                <select
                  value={arenaAi3}
                  onChange={(e) => setArenaAi3(e.target.value as AIType | 'none')}
                  className="w-full rounded-lg border border-slate-300 bg-[#FBF9F4] px-3 py-2 text-xs text-slate-900 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100"
                >
                  <option value="none">{t.game.aiMode.noneSeat}</option>
                  <option value="basic_strategy">{t.game.aiMode.aiTypes.basic_strategy}</option>
                  <option value="ev_maximizer">{t.game.aiMode.aiTypes.ev_maximizer}</option>
                  <option value="random">{t.game.aiMode.aiTypes.random}</option>
                </select>
              </div>
            </div>
          )}
        </div>

        {/* Bankroll & Risk Management Card (hidden in pure AI vs AI mode to reduce clutter) */}
        {playMode !== 'ai_vs_ai' && (
          <div className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:p-6 dark:border-[#1E352B] dark:bg-[#0B1612]">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3 dark:border-[#1E352B]">
              <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
                {t.game.bankroll.title}
              </h2>
              <button
                type="button"
                onClick={() => handleResetBankroll(startingBankroll)}
                className="inline-flex min-h-[36px] items-center gap-1.5 text-xs font-medium text-emerald-800 hover:text-emerald-950 dark:text-emerald-400 dark:hover:text-emerald-300 whitespace-nowrap shrink-0"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                {t.game.bankroll.resetBtn}
              </button>
            </div>

            <div className="mt-4 grid grid-cols-3 gap-3 text-xs">
              <div>
                <p className="text-slate-500 dark:text-slate-400">{t.game.bankroll.currentLabel}</p>
                <p className="mt-0.5 font-mono text-base font-bold text-slate-900 dark:text-slate-50 tabular-nums">
                  ${currentBankroll.toLocaleString()}
                </p>
              </div>
              <div>
                <p className="text-slate-500 dark:text-slate-400">{t.game.bankroll.peakLabel}</p>
                <p className="mt-0.5 font-mono text-base font-semibold text-slate-800 dark:text-slate-200 tabular-nums">
                  ${peakBankroll.toLocaleString()}
                </p>
              </div>
              <div>
                <p className="text-slate-500 dark:text-slate-400">{t.game.bankroll.drawdownLabel}</p>
                <p className="mt-0.5 font-mono text-base font-semibold text-rose-600 dark:text-rose-400 tabular-nums">
                  {maxDrawdownPct.toFixed(1)}%
                </p>
              </div>
            </div>

            <div className="mt-4">
              <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                {t.game.bankroll.initialLabel}
              </label>
              <div className="grid grid-cols-4 gap-1 rounded-lg bg-[#E8E1D3] p-1 dark:bg-slate-800/90">
                {BANKROLL_PRESETS.map((amt) => (
                  <button
                    key={amt}
                    type="button"
                    onClick={() => handleResetBankroll(amt)}
                    className={`min-h-[38px] rounded-md py-1.5 font-mono text-xs font-medium transition-colors whitespace-nowrap ${
                      startingBankroll === amt
                        ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    ${amt >= 1000 ? `${amt / 1000}k` : amt}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Basic Strategy Trainer Stats & Mistake Log */}
        {playMode !== 'ai_vs_ai' && (
          <div className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:p-6 dark:border-[#1E352B] dark:bg-[#0B1612]">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3 dark:border-[#1E352B]">
              <div className="flex items-center gap-2">
                <GraduationCap className="h-4 w-4 text-emerald-800 dark:text-emerald-400" aria-hidden="true" />
                <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
                  {t.game.trainer.statsTitle}
                </h2>
              </div>
              <button
                type="button"
                onClick={() => {
                  setLastFeedback(null);
                  setTrainerStats({ totalDecisions: 0, correctDecisions: 0, totalEvLossPercent: 0, mistakes: [] });
                }}
                className="min-h-[36px] text-xs font-medium text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200 whitespace-nowrap"
              >
                {t.game.trainer.resetStats}
              </button>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 border-b border-slate-100 pb-4 text-xs dark:border-[#1E352B]">
              <div>
                <p className="text-slate-500 dark:text-slate-400">{t.game.trainer.accuracy}</p>
                <p className="mt-0.5 font-mono text-lg font-bold text-emerald-700 dark:text-emerald-400 tabular-nums">
                  {accuracyPct.toFixed(1)}%
                </p>
                <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                  {t.game.trainer.decisionsCount(trainerStats.correctDecisions, trainerStats.totalDecisions)}
                </p>
              </div>
              <div>
                <p className="text-slate-500 dark:text-slate-400">{t.game.trainer.evLossTotal}</p>
                <p className="mt-0.5 font-mono text-lg font-bold text-rose-600 dark:text-rose-400 tabular-nums">
                  -{trainerStats.totalEvLossPercent.toFixed(2)}%
                </p>
              </div>
            </div>

            <div className="mt-3">
              {trainerStats.mistakes.length === 0 ? (
                <p className="text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                  {t.game.trainer.noMistakes}
                </p>
              ) : (
                <div className="flex flex-col gap-2">
                  <p className="text-xs font-medium text-slate-700 dark:text-slate-300">
                    {t.game.trainer.recentMistakes}
                  </p>
                  <ul className="flex max-h-40 flex-col gap-1.5 overflow-y-auto pr-1 text-xs">
                    {trainerStats.mistakes.map((m) => (
                      <li
                        key={m.id}
                        className="flex items-center justify-between gap-2 rounded-lg bg-[#F3EFE6] px-2.5 py-2 dark:bg-slate-800/70"
                      >
                        <span className="text-slate-700 dark:text-slate-200">
                          {t.game.trainer.mistakeLine(
                            formatStrategyKeyLabel(m.playerKey, locale),
                            m.dealerUpcard,
                            formatActionName(m.chosenAction, locale),
                            formatActionName(m.recommendedAction, locale),
                            m.evLossPercent,
                          )}
                        </span>
                        {onInspectSpot &&
                          m.playerCards.length === 2 &&
                          VALID_RANKS.has(m.playerCards[0] as Rank) &&
                          VALID_RANKS.has(m.playerCards[1] as Rank) &&
                          VALID_RANKS.has(m.dealerUpcard as Rank) && (
                            <button
                              type="button"
                              onClick={() =>
                                onInspectSpot(
                                  m.playerCards[0] as Rank,
                                  m.playerCards[1] as Rank,
                                  m.dealerUpcard as Rank,
                                )
                              }
                              className="shrink-0 font-medium text-emerald-700 hover:underline dark:text-emerald-400 whitespace-nowrap"
                            >
                              {t.game.trainer.inspectSpot}
                            </button>
                          )}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Table Configuration Card */}
        <div className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:p-6 dark:border-[#1E352B] dark:bg-[#0B1612]">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3 dark:border-[#1E352B]">
            <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
              {t.game.configTitle}
            </h2>
            <button
              type="button"
              disabled={interactionLocked}
              onClick={() => startVisualShuffle('init')}
              className="inline-flex min-h-[36px] items-center gap-1.5 text-xs font-medium text-emerald-800 hover:text-emerald-950 disabled:opacity-45 dark:text-emerald-400 dark:hover:text-emerald-300 whitespace-nowrap shrink-0"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              {t.game.resetShoe}
            </button>
          </div>

          <div className="mt-5 flex flex-col gap-5 text-sm">
            {playMode !== 'ai_vs_ai' && (
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                  {t.game.trainer.modeLabel}
                </label>
                <div className="grid grid-cols-3 gap-1 rounded-lg bg-[#E8E1D3] p-1 dark:bg-slate-800/90">
                  {(
                    [
                      ['assist', t.game.trainer.assistMode],
                      ['quiz', t.game.trainer.quizMode],
                      ['off', t.game.trainer.offMode],
                    ] as const
                  ).map(([mode, label]) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setGuidanceMode(mode)}
                      className={`min-h-[38px] rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        guidanceMode === mode
                          ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                          : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                {t.game.deckLabel}
              </label>
              <div className="grid grid-cols-3 gap-1.5 rounded-lg bg-[#E8E1D3] p-1 dark:bg-slate-800/90">
                {[1, 2, 6].map((decks) => (
                  <button
                    key={decks}
                    type="button"
                    disabled={isShuffling}
                    onClick={() => setNumDecks(decks)}
                    className={`min-h-[38px] rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      numDecks === decks
                        ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                    }`}
                  >
                    {decks === 1 ? t.game.deckBtn1 : t.game.deckBtnN(decks)}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                {t.game.soft17Label}
              </label>
              <div className="grid grid-cols-2 gap-1.5 rounded-lg bg-[#E8E1D3] p-1 dark:bg-slate-800/90">
                <button
                  type="button"
                  disabled={isShuffling}
                  onClick={() => setStandOnSoft17(true)}
                  className={`min-h-[38px] rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    standOnSoft17
                      ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {t.game.s17Btn}
                </button>
                <button
                  type="button"
                  disabled={isShuffling}
                  onClick={() => setStandOnSoft17(false)}
                  className={`min-h-[38px] rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    !standOnSoft17
                      ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {t.game.h17Btn}
                </button>
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                {t.game.visibilityLabel}
              </label>
              <div className="grid grid-cols-2 gap-1.5 rounded-lg bg-[#E8E1D3] p-1 dark:bg-slate-800/90">
                <button
                  type="button"
                  disabled={isShuffling}
                  onClick={() => setDealMode('face_up')}
                  className={`min-h-[38px] rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    dealMode === 'face_up'
                      ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {t.game.faceUpBtn}
                </button>
                <button
                  type="button"
                  disabled={isShuffling}
                  onClick={() => setDealMode('face_down')}
                  className={`min-h-[38px] rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    dealMode === 'face_down'
                      ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {t.game.faceDownBtn}
                </button>
              </div>
            </div>

            <div className="flex items-center justify-between border-t border-slate-100 pt-4 dark:border-[#1E352B]">
              <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                {t.game.tableSoundLabel}
              </span>
              <button
                type="button"
                onClick={() => setMuted((m) => !m)}
                aria-label={muted ? t.game.unmuteAria : t.game.muteAria}
                className="inline-flex min-h-[38px] items-center gap-1.5 rounded-md bg-[#E8E1D3] px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-200 dark:bg-[#142720] dark:text-slate-200 dark:hover:bg-slate-700 whitespace-nowrap shrink-0"
              >
                {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
                <span>{muted ? t.game.muted : t.game.soundOn}</span>
              </button>
            </div>
          </div>
        </div>

        {/* API Viewer Perspective */}
        <div className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:p-6 dark:border-[#1E352B] dark:bg-[#0B1612]">
          <div className="flex items-center gap-2 border-b border-slate-100 pb-3 dark:border-[#1E352B]">
            <Eye className="h-4 w-4 text-emerald-800 dark:text-emerald-400" aria-hidden="true" />
            <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
              {t.game.perspectiveTitle}
            </h2>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
            {t.game.perspectiveDescPre}
            <code className="font-mono text-slate-800 dark:text-slate-100">GET /api/games/{'{id}'}</code>
            {t.game.perspectiveDescPost}
          </p>

          <div className="mt-4 flex flex-wrap gap-1.5">
            {Object.keys(seatTokens).map((pid) => (
              <button
                key={pid}
                type="button"
                disabled={interactionLocked}
                onClick={() => void handlePerspectiveChange(pid)}
                className={`min-h-[38px] rounded-md px-3 py-1.5 font-mono text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  viewerPerspective === pid
                    ? 'bg-[#0B3D2E] text-white dark:bg-[#135A44]'
                    : 'bg-[#E8E1D3] text-slate-700 hover:bg-slate-200 dark:bg-[#142720] dark:text-slate-300 dark:hover:bg-slate-700'
                }`}
              >
                {pid}
              </button>
            ))}
            <button
              type="button"
              disabled={interactionLocked}
              onClick={() => void handlePerspectiveChange('observer')}
              className={`min-h-[38px] rounded-md px-3 py-1.5 font-mono text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                viewerPerspective === 'observer'
                  ? 'bg-slate-900 text-white dark:bg-slate-200 dark:text-slate-950'
                  : 'bg-[#E8E1D3] text-slate-700 hover:bg-slate-200 dark:bg-[#142720] dark:text-slate-300 dark:hover:bg-slate-700'
              }`}
            >
              {t.game.observerBtn}
            </button>
          </div>
        </div>
      </aside>
    </div>
  );
}
