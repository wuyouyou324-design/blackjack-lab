import { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  Eye,
  EyeOff,
  GraduationCap,
  Lightbulb,
  RotateCcw,
  ShieldAlert,
  TrendingUp,
  Volume2,
  VolumeX,
  XCircle,
} from 'lucide-react';
import {
  createGameSession,
  fetchGameState,
  startNewRound,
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
  DealMode,
  DecisionFeedback,
  HandOutcome,
  PlayerAction,
  PublicGameState,
  PublicHandView,
  Rank,
  StrategyAdvice,
} from '../types/blackjack';
import { playTone } from '../utils/sound';
import { PlayingCard } from './PlayingCard';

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

function outcomeToneClass(outcome: HandOutcome): string {
  switch (outcome) {
    case 'natural_blackjack':
      return 'text-amber-300';
    case 'win':
      return 'text-emerald-300';
    case 'push':
      return 'text-slate-200';
    case 'bust':
    case 'loss':
      return 'text-rose-300';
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
  const [numDecks, setNumDecks] = useState<number>(6);
  const [standOnSoft17, setStandOnSoft17] = useState<boolean>(true);
  const [dealMode, setDealMode] = useState<DealMode>('face_up');
  const [seatCount, setSeatCount] = useState<1 | 2>(1);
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

  const [gameId, setGameId] = useState<string | null>(null);
  const [seatTokens, setSeatTokens] = useState<Record<string, string>>({});
  const [viewerPerspective, setViewerPerspective] = useState<string>('player_1');
  const [gameState, setGameState] = useState<PublicGameState | null>(null);
  const [strategyHint, setStrategyHint] = useState<StrategyAdvice | null>(null);

  const [sessionProfit, setSessionProfit] = useState<number>(0);
  const [roundsPlayed, setRoundsPlayed] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    try {
      window.localStorage.setItem(TRAINER_STORAGE_KEY, JSON.stringify(trainerStats));
    } catch {
      // Ignore storage write errors
    }
  }, [trainerStats]);

  const settleIfNeeded = useCallback(
    (prev: PublicGameState | null, next: PublicGameState) => {
      if (prev?.phase !== 'settled' && next.phase === 'settled') {
        const primaryPlayer = next.players[0];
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

        if (roundNet > 0) {
          playTone('win', muted);
        } else if (roundNet < 0) {
          playTone('bust', muted);
        }
      }
    },
    [muted],
  );

  const initTable = useCallback(async () => {
    setLoading(true);
    setError(null);
    setLastFeedback(null);
    const players = seatCount === 2 ? ['alice', 'bob'] : ['player_1'];
    const safeInitialBet = Math.min(betAmount, Math.max(10, currentBankroll > 0 ? currentBankroll : startingBankroll));
    try {
      const created = await createGameSession({
        player_ids: players,
        deal_mode: dealMode,
        num_decks: numDecks,
        penetration: 0.75,
        auto_reshuffle_shoe: true,
        stand_on_soft_17: standOnSoft17,
        blackjack_payout_ratio: 1.5,
        allow_double_after_split: true,
        split_by_value: true,
        dealer_peek_for_blackjack: true,
        initial_bet: currentBankroll > 0 ? safeInitialBet : null,
      });

      setGameId(created.game_id);
      setSeatTokens(created.seat_tokens);

      const defaultViewer = players[0];
      setViewerPerspective(defaultViewer);

      if (players.length > 1) {
        const viewRes = await fetchGameState(
          created.game_id,
          created.seat_tokens[defaultViewer],
          defaultViewer,
        );
        setGameState(viewRes.state);
        setStrategyHint(viewRes.strategy_hint);
        settleIfNeeded(null, viewRes.state);
      } else {
        setGameState(created.state);
        setStrategyHint(created.strategy_hint);
        settleIfNeeded(null, created.state);
      }
      playTone('deal', muted);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.game.errors.initFailed);
    } finally {
      setLoading(false);
    }
  }, [
    betAmount,
    currentBankroll,
    dealMode,
    muted,
    numDecks,
    seatCount,
    settleIfNeeded,
    standOnSoft17,
    startingBankroll,
    t.game.errors.initFailed,
  ]);

  useEffect(() => {
    void initTable();
  }, [newTableSignal, seatCount, dealMode, numDecks, standOnSoft17]);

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
    if (!gameId) return;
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
    if (currentBankroll <= 0) {
      setError(t.game.bankroll.bankruptBanner);
      return;
    }
    if (betAmount > currentBankroll) {
      setError(t.game.bankroll.insufficientError);
      return;
    }
    if (!gameId) {
      await initTable();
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
      settleIfNeeded(prev, res.state);
      playTone('deal', muted);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.game.errors.dealFailed);
    } finally {
      setLoading(false);
    }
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
      if (!gameId || !gameState || gameState.phase !== 'player_turn' || !gameState.active_player_id) {
        return;
      }
      const activePlayer = gameState.active_player_id;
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
          settleIfNeeded(prev, projected.state);
        } else {
          setGameState(res.state);
          setStrategyHint(res.strategy_hint);
          settleIfNeeded(prev, res.state);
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
      muted,
      recordDecisionFeedback,
      seatTokens,
      settleIfNeeded,
      t.game.errors.missingToken,
      t.game.errors.rejected,
      viewerPerspective,
    ],
  );

  const activePlayer = gameState?.active_player_id ?? null;
  const activeHandIdx = gameState?.active_hand_index ?? null;
  const activeHand: PublicHandView | null =
    gameState && activePlayer && activeHandIdx !== null
      ? gameState.players.find((p) => p.player_id === activePlayer)?.hands[activeHandIdx] ?? null
      : null;

  const isPlayerTurn = gameState?.phase === 'player_turn' && activeHand !== null;
  const hasStackForExtraBet = activeHand ? currentBankroll >= activeHand.bet : true;
  const canDouble = isPlayerTurn && activeHand !== null && canDoubleHand(activeHand, true) && hasStackForExtraBet;
  const canSplit = isPlayerTurn && activeHand !== null && canSplitHand(activeHand, true) && hasStackForExtraBet;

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
      if (isPlayerTurn && !loading) {
        if (key === 'h') void handleAction('hit');
        else if (key === 's') void handleAction('stand');
        else if (key === 'd' && canDouble) void handleAction('double_down');
        else if (key === 'p' && canSplit) void handleAction('split');
      } else if (gameState?.phase === 'settled' && !loading && key === ' ') {
        event.preventDefault();
        void handleDealNextRound();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  return (
    <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
      <section className="lg:col-span-8 flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-3 text-sm text-slate-600 dark:border-slate-800 dark:text-slate-300">
          <div className="flex flex-wrap items-center gap-3 tabular-nums">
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

          <div className="flex items-center gap-4 font-mono text-sm tabular-nums">
            <span className="text-slate-500 dark:text-slate-400">{t.game.rounds(roundsPlayed)}</span>
            <span className="text-slate-800 dark:text-slate-200">
              {t.game.bankroll.currentLabel}: <strong>${currentBankroll.toLocaleString()}</strong>
            </span>
            <span
              className={
                sessionProfit >= 0
                  ? 'font-semibold text-emerald-700 dark:text-emerald-400'
                  : 'font-semibold text-red-600 dark:text-rose-400'
              }
            >
              {t.game.sessionNet}
              {sessionProfit >= 0 ? `+$${sessionProfit.toFixed(0)}` : `-$${Math.abs(sessionProfit).toFixed(0)}`}
            </span>
          </div>
        </div>

        <div className="felt-surface relative flex min-h-[520px] flex-col justify-between rounded-2xl border border-emerald-950/30 p-6 text-white shadow-sm dark:border-emerald-900/50 sm:p-8">
          <div className="flex flex-col items-center gap-3">
            <div className="flex items-center gap-3 text-xs font-medium tracking-wide text-emerald-100/90">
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

            <div className="flex min-h-[116px] items-center justify-center pl-4">
              {gameState?.dealer.cards.map((card, idx) => (
                <PlayingCard key={`dealer-${idx}`} card={card} index={idx} />
              ))}
            </div>
          </div>

          <div className="my-4 border-y border-white/15 py-2.5 text-center">
            <p className="font-display text-sm tracking-wide text-amber-200/90">
              {t.game.tableBanner(standOnSoft17)}
            </p>
          </div>

          <div
            className={`grid gap-6 ${
              gameState && gameState.players.length > 1 ? 'grid-cols-1 md:grid-cols-2' : 'grid-cols-1'
            }`}
          >
            {gameState?.players.map((player) => {
              const isViewer = gameState.viewer_id === player.player_id;
              return (
                <div key={player.player_id} className="flex flex-col items-center gap-3">
                  <div className="flex items-center gap-2 text-xs font-medium text-emerald-100/90">
                    <span className="font-mono uppercase">{player.player_id}</span>
                    {dealMode === 'face_down' && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>{isViewer ? t.game.authorizedView : t.game.maskedByApi}</span>
                      </>
                    )}
                    {gameState.active_player_id === player.player_id && gameState.phase === 'player_turn' && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="font-semibold text-amber-300">{t.game.activeTurn}</span>
                      </>
                    )}
                  </div>

                  <div className="flex flex-wrap items-start justify-center gap-6">
                    {player.hands.map((hand, handIndex) => {
                      const isActiveHand =
                        gameState.phase === 'player_turn' &&
                        gameState.active_player_id === player.player_id &&
                        gameState.active_hand_index === handIndex;

                      return (
                        <div
                          key={`${player.player_id}-hand-${handIndex}`}
                          className={`flex flex-col items-center gap-2.5 rounded-xl px-4 py-3 transition-colors ${
                            isActiveHand
                              ? 'bg-white/10 ring-1 ring-amber-300/80'
                              : 'bg-black/15'
                          }`}
                        >
                          <div className="flex items-center pl-4">
                            {hand.cards.map((card, cardIdx) => (
                              <PlayingCard
                                key={`${player.player_id}-${handIndex}-${cardIdx}`}
                                card={card}
                                index={cardIdx}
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
                                <span className="text-amber-300">{t.game.doubled}</span>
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

        {/* Hi-Lo Live Card Counting HUD */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs dark:border-slate-800 dark:bg-slate-900">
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

            {showCountNumbers && (
              <button
                type="button"
                disabled={isPlayerTurn || loading || currentBankroll < tcSuggestedBet}
                onClick={() => setBetAmount(tcSuggestedBet)}
                className="rounded-md bg-emerald-50 px-2.5 py-1 font-sans text-xs font-medium text-emerald-800 transition-colors hover:bg-emerald-100 disabled:opacity-50 dark:bg-emerald-950/60 dark:text-emerald-300 dark:hover:bg-emerald-950 whitespace-nowrap shrink-0"
              >
                {t.game.counting.suggestedBet(tcMultiplier, tcSuggestedBet)}
              </button>
            )}

            {hideCountForQuiz && (
              <button
                type="button"
                onClick={() => setPeekCount((p) => !p)}
                className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 font-sans text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap"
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
              className={`rounded-md px-2.5 py-1 font-sans text-xs font-medium transition-colors whitespace-nowrap ${
                hideCountForQuiz
                  ? 'bg-amber-100 text-amber-900 dark:bg-amber-950/70 dark:text-amber-300'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700'
              }`}
            >
              {hideCountForQuiz ? t.game.counting.quizHideCount : t.game.counting.showCount}
            </button>
          </div>
        </div>

        {/* Assist Hint OR Trainer Quiz Instant Feedback */}
        {guidanceMode === 'assist' && strategyHint && isPlayerTurn && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm dark:border-slate-800 dark:bg-slate-900">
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
              {formatStrategyKeyLabel(strategyHint.player_key, locale)} {t.game.hintVs} {strategyHint.dealer_upcard}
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
                  className="rounded-md border border-rose-300 bg-white px-3 py-1 text-xs font-semibold text-rose-800 hover:bg-rose-50 dark:border-rose-800 dark:bg-slate-900 dark:text-rose-300 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
                >
                  {t.game.trainer.inspectSpot}
                </button>
              )}
          </div>
        )}

        {currentBankroll <= 0 && gameState?.phase !== 'player_turn' && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-950 dark:border-amber-800/70 dark:bg-amber-950/50 dark:text-amber-100"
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

        <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={!isPlayerTurn || loading}
              onClick={() => void handleAction('hit')}
              className="min-h-[44px] rounded-lg bg-emerald-800 px-5 py-2 text-sm font-semibold text-white transition-colors hover:bg-emerald-900 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400 dark:bg-emerald-700 dark:hover:bg-emerald-600 dark:disabled:bg-slate-800 dark:disabled:text-slate-600 whitespace-nowrap shrink-0"
            >
              {t.game.actions.hit}
            </button>
            <button
              type="button"
              disabled={!isPlayerTurn || loading}
              onClick={() => void handleAction('stand')}
              className="min-h-[44px] rounded-lg bg-slate-900 px-5 py-2 text-sm font-semibold text-white transition-colors hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400 dark:bg-slate-100 dark:text-slate-950 dark:hover:bg-white dark:disabled:bg-slate-800 dark:disabled:text-slate-600 whitespace-nowrap shrink-0"
            >
              {t.game.actions.stand}
            </button>
            <button
              type="button"
              disabled={!canDouble || loading}
              onClick={() => void handleAction('double_down')}
              className="min-h-[44px] rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-800 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:border-slate-200 disabled:text-slate-400 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:bg-slate-700 dark:disabled:border-slate-800 dark:disabled:bg-slate-900 dark:disabled:text-slate-600 whitespace-nowrap shrink-0"
            >
              {t.game.actions.doubleDown}
            </button>
            <button
              type="button"
              disabled={!canSplit || loading}
              onClick={() => void handleAction('split')}
              className="min-h-[44px] rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-800 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:border-slate-200 disabled:text-slate-400 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:bg-slate-700 dark:disabled:border-slate-800 dark:disabled:bg-slate-900 dark:disabled:text-slate-600 whitespace-nowrap shrink-0"
            >
              {t.game.actions.split}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800/90">
              {BET_PRESETS.map((amt) => (
                <button
                  key={amt}
                  type="button"
                  disabled={isPlayerTurn || loading || amt > currentBankroll}
                  onClick={() => setBetAmount(amt)}
                  className={`rounded-md px-2.5 py-1.5 font-mono text-xs font-medium tabular-nums transition-colors whitespace-nowrap shrink-0 ${
                    betAmount === amt
                      ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  } disabled:opacity-40`}
                >
                  ${amt}
                </button>
              ))}
            </div>

            <button
              type="button"
              disabled={isPlayerTurn || loading || currentBankroll <= 0}
              onClick={() => void handleDealNextRound()}
              className="min-h-[44px] rounded-lg bg-amber-600 px-5 py-2 text-sm font-semibold text-white transition-colors hover:bg-amber-700 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400 dark:bg-amber-600 dark:hover:bg-amber-500 dark:disabled:bg-slate-800 dark:disabled:text-slate-600 whitespace-nowrap shrink-0"
            >
              {gameState?.phase === 'settled' ? t.game.actions.dealNextRound : t.game.actions.dealRound}
            </button>
          </div>
        </div>
      </section>

      <aside className="lg:col-span-4 flex flex-col gap-6">
        {/* Bankroll & Risk Management Card */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3 dark:border-slate-800">
            <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
              {t.game.bankroll.title}
            </h2>
            <button
              type="button"
              onClick={() => handleResetBankroll(startingBankroll)}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-800 hover:text-emerald-950 dark:text-emerald-400 dark:hover:text-emerald-300 whitespace-nowrap shrink-0"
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
            <div className="grid grid-cols-4 gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800/90">
              {BANKROLL_PRESETS.map((amt) => (
                <button
                  key={amt}
                  type="button"
                  onClick={() => handleResetBankroll(amt)}
                  className={`rounded-md py-1.5 font-mono text-xs font-medium transition-colors whitespace-nowrap ${
                    startingBankroll === amt
                      ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  ${amt >= 1000 ? `${amt / 1000}k` : amt}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Basic Strategy Trainer Stats & Mistake Log */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3 dark:border-slate-800">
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
              className="text-xs font-medium text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200 whitespace-nowrap"
            >
              {t.game.trainer.resetStats}
            </button>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 border-b border-slate-100 pb-4 text-xs dark:border-slate-800">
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
                      className="flex items-center justify-between gap-2 rounded-lg bg-slate-50 px-2.5 py-2 dark:bg-slate-800/70"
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

        {/* Table Configuration Card */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3 dark:border-slate-800">
            <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
              {t.game.configTitle}
            </h2>
            <button
              type="button"
              onClick={() => void initTable()}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-800 hover:text-emerald-950 dark:text-emerald-400 dark:hover:text-emerald-300 whitespace-nowrap shrink-0"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              {t.game.resetShoe}
            </button>
          </div>

          <div className="mt-5 flex flex-col gap-5 text-sm">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                {t.game.trainer.modeLabel}
              </label>
              <div className="grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800/90">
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
                    className={`rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      guidanceMode === mode
                        ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                {t.game.deckLabel}
              </label>
              <div className="grid grid-cols-3 gap-1.5 rounded-lg bg-slate-100 p-1 dark:bg-slate-800/90">
                {[1, 2, 6].map((decks) => (
                  <button
                    key={decks}
                    type="button"
                    onClick={() => setNumDecks(decks)}
                    className={`rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      numDecks === decks
                        ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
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
              <div className="grid grid-cols-2 gap-1.5 rounded-lg bg-slate-100 p-1 dark:bg-slate-800/90">
                <button
                  type="button"
                  onClick={() => setStandOnSoft17(true)}
                  className={`rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    standOnSoft17
                      ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {t.game.s17Btn}
                </button>
                <button
                  type="button"
                  onClick={() => setStandOnSoft17(false)}
                  className={`rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    !standOnSoft17
                      ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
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
              <div className="grid grid-cols-2 gap-1.5 rounded-lg bg-slate-100 p-1 dark:bg-slate-800/90">
                <button
                  type="button"
                  onClick={() => setDealMode('face_up')}
                  className={`rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    dealMode === 'face_up'
                      ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {t.game.faceUpBtn}
                </button>
                <button
                  type="button"
                  onClick={() => setDealMode('face_down')}
                  className={`rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    dealMode === 'face_down'
                      ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {t.game.faceDownBtn}
                </button>
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-400">
                {t.game.seatsLabel}
              </label>
              <div className="grid grid-cols-2 gap-1.5 rounded-lg bg-slate-100 p-1 dark:bg-slate-800/90">
                <button
                  type="button"
                  onClick={() => setSeatCount(1)}
                  className={`rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    seatCount === 1
                      ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {t.game.seat1Btn}
                </button>
                <button
                  type="button"
                  onClick={() => setSeatCount(2)}
                  className={`rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    seatCount === 2
                      ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {t.game.seat2Btn}
                </button>
              </div>
            </div>

            <div className="flex items-center justify-between border-t border-slate-100 pt-4 dark:border-slate-800">
              <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                {t.game.tableSoundLabel}
              </span>
              <button
                type="button"
                onClick={() => setMuted((m) => !m)}
                aria-label={muted ? t.game.unmuteAria : t.game.muteAria}
                className="inline-flex items-center gap-1.5 rounded-md bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 whitespace-nowrap shrink-0"
              >
                {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
                <span>{muted ? t.game.muted : t.game.soundOn}</span>
              </button>
            </div>
          </div>
        </div>

        {/* API Viewer Perspective */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-2 border-b border-slate-100 pb-3 dark:border-slate-800">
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
                onClick={() => void handlePerspectiveChange(pid)}
                className={`rounded-md px-3 py-1.5 font-mono text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  viewerPerspective === pid
                    ? 'bg-emerald-800 text-white dark:bg-emerald-700'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700'
                }`}
              >
                {pid}
              </button>
            ))}
            <button
              type="button"
              onClick={() => void handlePerspectiveChange('observer')}
              className={`rounded-md px-3 py-1.5 font-mono text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                viewerPerspective === 'observer'
                  ? 'bg-slate-900 text-white dark:bg-slate-200 dark:text-slate-950'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700'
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
