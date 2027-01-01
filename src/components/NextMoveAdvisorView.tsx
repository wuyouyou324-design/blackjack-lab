import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  CheckCircle2,
  ChevronDown,
  ChevronsUp,
  Dices,
  Hand as HandIcon,
  Plus,
  PlusCircle,
  RotateCcw,
  Split,
  Undo2,
  X,
} from 'lucide-react';
import { analyzeDecisionV11, fetchStrategyAdvice } from '../api/client';
import { compareNextMoveModels } from '../api/nextMoveAi';
import { usePreferences } from '../contexts/PreferencesContext';
import { formatActionName, formatLocalizedRationale } from '../i18n/translations';
import type {
  ActionEvaluationV11,
  CardView,
  DecisionAnalyzeResponse,
  DecisionDeckCount,
  Rank,
  StrategyAdvice,
} from '../types/blackjack';
import type { NextMoveCompareResponse } from '../types/nextMoveAi';
import { NextMoveModelComparison } from './NextMoveModelComparison';
import { PlayingCard } from './PlayingCard';

const RANKS: Rank[] = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];
const DECK_OPTIONS: DecisionDeckCount[] = [1, 2, 6, 8];
const PREVIEW_SUITS = ['Spades', 'Hearts', 'Diamonds', 'Clubs'] as const;

interface NextMoveAdvisorViewProps {
  randomSignal: number;
}

function classifyHand(cards: Rank[], isSplitHand: boolean): {
  total: number;
  isSoft: boolean;
  isPair: boolean;
  isNaturalBj: boolean;
  isBust: boolean;
} {
  let total = 0;
  let aces = 0;
  for (const r of cards) {
    if (r === 'A') {
      aces += 1;
      total += 11;
    } else if (r === 'K' || r === 'Q' || r === 'J' || r === '10') {
      total += 10;
    } else {
      total += Number(r);
    }
  }
  let softAces = aces;
  while (total > 21 && softAces > 0) {
    total -= 10;
    softAces -= 1;
  }
  const isSoft = softAces > 0;
  const isBust = total > 21;
  const isNaturalBj = !isSplitHand && cards.length === 2 && total === 21;
  const val = (r: Rank) =>
    r === 'A' ? 11 : r === 'K' || r === 'Q' || r === 'J' || r === '10' ? 10 : Number(r);
  const isPair = !isSplitHand && cards.length === 2 && val(cards[0]) === val(cards[1]);
  return { total, isSoft, isPair, isNaturalBj, isBust };
}

function getActionIcon(action: string) {
  switch (action) {
    case 'hit':
      return PlusCircle;
    case 'stand':
      return HandIcon;
    case 'double_down':
      return ChevronsUp;
    case 'split':
      return Split;
    default:
      return CheckCircle2;
  }
}

function getActionToneClasses(action: string | null): {
  badgeBg: string;
  badgeText: string;
  badgeBorder: string;
} {
  switch (action) {
    case 'hit':
      return {
        badgeBg: 'bg-sky-500/20',
        badgeText: 'text-sky-200',
        badgeBorder: 'border-sky-300/40',
      };
    case 'stand':
      return {
        badgeBg: 'bg-emerald-500/25',
        badgeText: 'text-emerald-200',
        badgeBorder: 'border-emerald-300/40',
      };
    case 'double_down':
      return {
        badgeBg: 'bg-amber-500/25',
        badgeText: 'text-amber-200',
        badgeBorder: 'border-amber-300/45',
      };
    case 'split':
      return {
        badgeBg: 'bg-violet-500/25',
        badgeText: 'text-violet-200',
        badgeBorder: 'border-violet-300/45',
      };
    default:
      return {
        badgeBg: 'bg-rose-500/25',
        badgeText: 'text-rose-200',
        badgeBorder: 'border-rose-300/45',
      };
  }
}

export function NextMoveAdvisorView({ randomSignal }: NextMoveAdvisorViewProps) {
  const { locale, t } = usePreferences();

  const [playerCards, setPlayerCards] = useState<Rank[]>(['10', '6']);
  const [dealerUpcard, setDealerUpcard] = useState<Rank>('10');
  const [isSplitHand, setIsSplitHand] = useState<boolean>(false);
  const [numDecks, setNumDecks] = useState<DecisionDeckCount>(6);
  const [standOnSoft17, setStandOnSoft17] = useState<boolean>(true);
  const [allowDas, setAllowDas] = useState<boolean>(true);
  const [dealerPeek, setDealerPeek] = useState<boolean>(true);
  const [mobileRulesOpen, setMobileRulesOpen] = useState<boolean>(false);

  const [analysis, setAnalysis] = useState<DecisionAnalyzeResponse | null>(null);
  const [basicAdvice, setBasicAdvice] = useState<StrategyAdvice | null>(null);
  const [comparison, setComparison] = useState<NextMoveCompareResponse | null>(null);
  const [comparisonLoading, setComparisonLoading] = useState<boolean>(false);
  const [comparisonError, setComparisonError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const requestSeqRef = useRef<number>(0);

  const rankUsageCounts = useMemo(() => {
    const counts: Record<Rank, number> = {
      A: 0,
      '2': 0,
      '3': 0,
      '4': 0,
      '5': 0,
      '6': 0,
      '7': 0,
      '8': 0,
      '9': 0,
      '10': 0,
      J: 0,
      Q: 0,
      K: 0,
    };
    for (const r of playerCards) counts[r] += 1;
    counts[dealerUpcard] += 1;
    return counts;
  }, [dealerUpcard, playerCards]);

  const maxPerRank = 4 * numDecks;
  const capacityExceeded = useMemo(
    () => RANKS.some((r) => rankUsageCounts[r] > maxPerRank),
    [maxPerRank, rankUsageCounts],
  );

  const liveHand = useMemo(
    () => classifyHand(playerCards, isSplitHand),
    [isSplitHand, playerCards],
  );

  const dealRandomScenario = useCallback(() => {
    const pool: Rank[] = [];
    for (const r of RANKS) {
      for (let i = 0; i < 4 * numDecks; i++) {
        pool.push(r);
      }
    }
    const draw = () => {
      const idx = Math.floor(Math.random() * pool.length);
      return pool.splice(idx, 1)[0];
    };
    const c1 = draw();
    const c2 = draw();
    const up = draw();
    setPlayerCards([c1, c2]);
    setDealerUpcard(up);
    setIsSplitHand(false);
  }, [numDecks]);

  useEffect(() => {
    if (randomSignal > 0) {
      dealRandomScenario();
    }
  }, [dealRandomScenario, randomSignal]);

  useEffect(() => {
    if (playerCards.length < 2 || capacityExceeded) {
      setAnalysis(null);
      setBasicAdvice(null);
      setComparison(null);
      setComparisonLoading(false);
      setComparisonError(null);
      setLoading(false);
      setError(null);
      return;
    }

    const seq = ++requestSeqRef.current;
    setLoading(true);
    setComparisonLoading(true);
    setError(null);
    setComparisonError(null);

    const requestPayload = {
      player_cards: playerCards,
      dealer_upcard: dealerUpcard,
      num_decks: numDecks,
      known_removed_cards: [] as Rank[],
      rules: {
        stand_on_soft_17: standOnSoft17,
        blackjack_payout_ratio: 1.5,
        allow_double_after_split: allowDas,
        allow_resplit: false as const,
        split_by_value: true,
        dealer_peek_for_blackjack: dealerPeek,
      },
      calculation_mode: 'auto' as const,
      num_simulations: 6000,
      seed: 2026,
    };

    const timer = window.setTimeout(() => {
      const comparePromise = compareNextMoveModels({
        ...requestPayload,
        is_split_hand: isSplitHand,
      })
        .then((res) => ({ ok: true as const, data: res }))
        .catch((err: unknown) => ({
          ok: false as const,
          error: err instanceof Error ? err.message : t.nextMove.errors.failed,
        }));

      const advicePromise = liveHand.isBust
        ? Promise.resolve<StrategyAdvice | null>(null)
        : fetchStrategyAdvice({
            player_ranks: playerCards,
            dealer_upcard: dealerUpcard,
            stand_on_soft_17: standOnSoft17,
            allow_double_after_split: allowDas,
            is_split_hand: isSplitHand,
          });

      void Promise.all([comparePromise, advicePromise])
        .then(async ([compareResult, adviceRes]) => {
          if (seq !== requestSeqRef.current) return;
          setBasicAdvice(adviceRes);
          if (compareResult.ok) {
            setComparison(compareResult.data);
            setAnalysis(compareResult.data.oracle.raw_analysis);
            setComparisonError(null);
          } else {
            // Preserve existing Oracle functionality even if multi-model comparison fails
            setComparison(null);
            setComparisonError(compareResult.error);
            try {
              const fallbackOracle = await analyzeDecisionV11(requestPayload);
              if (seq !== requestSeqRef.current) return;
              setAnalysis(fallbackOracle);
            } catch (oracleErr: unknown) {
              if (seq !== requestSeqRef.current) return;
              setError(
                oracleErr instanceof Error ? oracleErr.message : t.nextMove.errors.failed,
              );
            }
          }
        })
        .catch((err: unknown) => {
          if (seq !== requestSeqRef.current) return;
          setError(err instanceof Error ? err.message : t.nextMove.errors.failed);
        })
        .finally(() => {
          if (seq !== requestSeqRef.current) return;
          setLoading(false);
          setComparisonLoading(false);
        });
    }, 140);

    return () => window.clearTimeout(timer);
  }, [
    allowDas,
    capacityExceeded,
    dealerPeek,
    dealerUpcard,
    isSplitHand,
    liveHand.isBust,
    numDecks,
    playerCards,
    standOnSoft17,
    t.nextMove.errors.failed,
  ]);

  const effectiveEvaluations: ActionEvaluationV11[] = useMemo(() => {
    if (!analysis) return [];
    let rows = analysis.action_evaluations;
    if (isSplitHand) {
      rows = rows.filter((row) => {
        if (row.action === 'split') return false;
        if (row.action === 'double_down' && !allowDas) return false;
        return true;
      });
    }
    return [...rows].sort((a, b) => b.ev_per_unit - a.ev_per_unit);
  }, [allowDas, analysis, isSplitHand]);

  const bestEval = effectiveEvaluations[0] ?? null;
  const recommendedAction = liveHand.isBust
    ? null
    : bestEval?.action ?? basicAdvice?.recommended_action ?? null;

  const handleAddPlayerCard = (rank: Rank) => {
    if (playerCards.length >= 21 || rankUsageCounts[rank] >= maxPerRank) return;
    setPlayerCards((prev) => [...prev, rank]);
  };

  const handleRemovePlayerCard = (index: number) => {
    setPlayerCards((prev) => prev.filter((_, idx) => idx !== index));
  };

  const handleUndoLastCard = () => {
    if (playerCards.length <= 2) return;
    setPlayerCards((prev) => prev.slice(0, -1));
  };

  const handleDrawRandomNextCard = () => {
    if (liveHand.isBust || liveHand.total >= 21 || playerCards.length >= 21) return;
    const remaining: Rank[] = [];
    for (const r of RANKS) {
      const avail = Math.max(0, maxPerRank - rankUsageCounts[r]);
      for (let i = 0; i < avail; i++) {
        remaining.push(r);
      }
    }
    if (remaining.length === 0) return;
    const drawn = remaining[Math.floor(Math.random() * remaining.length)];
    setPlayerCards((prev) => [...prev, drawn]);
  };

  const handleSelectDealerUpcard = (rank: Rank) => {
    if (rank === dealerUpcard) return;
    if (rankUsageCounts[rank] >= maxPerRank) return;
    setDealerUpcard(rank);
  };

  const applyPreset = (player: readonly Rank[], dealer: Rank) => {
    setPlayerCards([...player]);
    setDealerUpcard(dealer);
    setIsSplitHand(false);
  };

  const previewPlayerCards: CardView[] = playerCards.map((rank, i) => ({
    rank,
    suit: PREVIEW_SUITS[i % PREVIEW_SUITS.length],
    hidden: false,
  }));

  const previewDealerCards: CardView[] = [
    { rank: dealerUpcard, suit: 'Spades', hidden: false },
    { rank: null, suit: null, hidden: true },
  ];

  const handTypeLabel = liveHand.isBust
    ? t.decisionModel.handClassification.bust
    : liveHand.isNaturalBj
      ? t.decisionModel.handClassification.natural_blackjack
      : liveHand.isPair
        ? t.decisionModel.handClassification.pair
        : liveHand.isSoft
          ? t.decisionModel.handClassification.soft
          : t.decisionModel.handClassification.hard;

  const actionTone = getActionToneClasses(recommendedAction);
  const VerdictIcon = getActionIcon(recommendedAction ?? 'bust');

  const dealerDistEntries = useMemo(() => {
    if (!analysis) return [];
    const order = ['Bust', '17', '18', '19', '20', '21', 'BJ'];
    return order
      .filter((key) => analysis.dealer_distribution[key] !== undefined)
      .map((key) => ({
        key,
        label: t.spot.dealerOutcomeLabels[key] ?? key,
        prob: analysis.dealer_distribution[key] ?? 0,
      }));
  }, [analysis, t.spot.dealerOutcomeLabels]);

  const dealerBustProb = analysis?.dealer_distribution['Bust'] ?? 0;

  const scrollToDetails = () => {
    document.getElementById('next-move-details')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <div className="flex flex-col gap-4 lg:gap-0">
      {/* Mobile Live Verdict Strip (visible immediately above card picker on phones) */}
      <div className="rounded-xl border border-emerald-900/20 bg-gradient-to-br from-[#0f3f27] to-[#082516] p-4 text-white shadow-sm lg:hidden">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="font-mono text-[11px] text-amber-200/90 tabular-nums">
              {playerCards.length > 0 ? playerCards.join(' + ') : '—'} ({liveHand.total}) vs{' '}
              {t.nextMove.dealerTag} {dealerUpcard}
            </div>
            <div className="mt-1.5 flex flex-wrap items-center gap-2">
              {playerCards.length < 2 ? (
                <span className="font-display text-lg font-bold text-amber-200">
                  {t.nextMove.needMoreCardsTitle}
                </span>
              ) : liveHand.isBust ? (
                <span className="inline-flex items-center gap-1.5 font-display text-lg font-bold text-rose-300">
                  <AlertTriangle className="h-4 w-4" aria-hidden="true" />
                  {t.nextMove.bustVerdict}
                </span>
              ) : loading && !analysis ? (
                <span className="text-sm font-medium text-emerald-100/85">
                  {t.nextMove.calculating}
                </span>
              ) : (
                <>
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-base font-bold ${actionTone.badgeBg} ${actionTone.badgeBorder} text-white`}
                  >
                    <VerdictIcon className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>
                      {liveHand.isNaturalBj
                        ? t.nextMove.naturalBjVerdict
                        : isSplitHand && liveHand.total === 21
                          ? t.nextMove.split21Verdict
                          : recommendedAction
                            ? formatActionName(recommendedAction, locale)
                            : '—'}
                    </span>
                  </span>
                  {bestEval && (
                    <span
                      className={`font-mono text-sm font-bold tabular-nums ${
                        bestEval.ev_per_unit >= 0 ? 'text-emerald-300' : 'text-rose-300'
                      }`}
                    >
                      {bestEval.ev_percent >= 0
                        ? `+${bestEval.ev_percent.toFixed(2)}%`
                        : `${bestEval.ev_percent.toFixed(2)}%`}{' '}
                      EV
                    </span>
                  )}
                </>
              )}
            </div>
          </div>

          <button
            type="button"
            onClick={scrollToDetails}
            className="inline-flex min-h-[40px] shrink-0 items-center gap-1 rounded-lg border border-emerald-200/25 bg-white/10 px-2.5 py-1.5 text-xs font-medium text-emerald-50 transition-colors active:scale-[0.98] hover:bg-white/15 whitespace-nowrap"
          >
            <span>{t.nextMove.mobileDetailsBtn}</span>
            <ArrowDown className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:gap-8">
        {/* Left Card Picker & Rules Panel */}
        <aside className="min-w-0 lg:col-span-5">
          <div className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:p-6 dark:border-[#1E352B] dark:bg-[#0B1612]">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
                  {t.nextMove.title}
                </h2>
                <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                  {t.nextMove.subtitle}
                </p>
              </div>
            </div>

            {/* Quick Classic Scenarios */}
            <div className="mt-4 sm:mt-5">
              <div className="mb-2 text-xs font-medium text-slate-600 dark:text-slate-400">
                {t.nextMove.presetsLabel}
              </div>
              <div className="no-scrollbar flex gap-2 overflow-x-auto pb-1 sm:flex-wrap sm:overflow-visible sm:pb-0">
                {t.nextMove.presets.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => applyPreset(preset.player, preset.dealer as Rank)}
                    className="min-h-[40px] shrink-0 rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-3 py-1.5 text-xs font-medium text-slate-700 transition-transform active:scale-[0.98] hover:border-emerald-600 hover:bg-emerald-50 hover:text-emerald-900 dark:border-[#264236] dark:bg-slate-800/80 dark:text-slate-200 dark:hover:border-emerald-500 dark:hover:bg-emerald-950/60 whitespace-nowrap"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Dealer Upcard Selector */}
            <div className="mt-5 border-t border-slate-100 pt-4 sm:mt-6 sm:pt-5 dark:border-[#1E352B]">
              <div className="mb-2 flex items-center justify-between text-xs">
                <label className="font-semibold text-slate-800 dark:text-slate-200">
                  {t.nextMove.dealerUpcardTitle}
                </label>
                <span className="font-mono font-bold text-emerald-800 dark:text-emerald-400">
                  {dealerUpcard}
                </span>
              </div>
              <div className="grid grid-cols-7 gap-1.5">
                {RANKS.map((r) => {
                  const selected = dealerUpcard === r;
                  const unavailable = !selected && rankUsageCounts[r] >= maxPerRank;
                  return (
                    <button
                      key={`dealer-pick-${r}`}
                      type="button"
                      disabled={unavailable}
                      onClick={() => handleSelectDealerUpcard(r)}
                      className={`min-h-[44px] rounded-lg font-mono text-sm font-bold transition-transform active:scale-[0.96] ${
                        selected
                          ? 'bg-[#0B3D2E] text-white shadow-sm dark:bg-emerald-600'
                          : 'border border-[#DDD5C4] bg-[#FBF9F4] text-slate-800 hover:border-emerald-600 hover:bg-emerald-50 disabled:cursor-not-allowed disabled:opacity-35 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:hover:border-emerald-500 dark:hover:bg-emerald-950/50'
                      }`}
                    >
                      {r}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Player Cards Input */}
            <div className="mt-5 border-t border-slate-100 pt-4 sm:mt-6 sm:pt-5 dark:border-[#1E352B]">
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-800 dark:text-slate-200">
                  {t.nextMove.playerCardsTitle}
                </span>
                <div className="flex flex-wrap items-center gap-1.5">
                  {playerCards.length > 2 && (
                    <button
                      type="button"
                      onClick={handleUndoLastCard}
                      className="inline-flex min-h-[36px] items-center gap-1 rounded-md px-2.5 py-1 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 whitespace-nowrap"
                    >
                      <Undo2 className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>{t.nextMove.undoStep}</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={dealRandomScenario}
                    className="inline-flex min-h-[36px] items-center gap-1 rounded-md px-2.5 py-1 text-xs font-medium text-emerald-700 transition-colors hover:bg-emerald-50 dark:text-emerald-400 dark:hover:bg-emerald-950/50 whitespace-nowrap"
                  >
                    <Dices className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{t.nextMove.randomHand}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setPlayerCards([])}
                    className="inline-flex min-h-[36px] items-center gap-1 rounded-md px-2.5 py-1 text-xs font-medium text-rose-600 transition-colors hover:bg-rose-50 dark:text-rose-400 dark:hover:bg-rose-950/50 whitespace-nowrap"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{t.nextMove.clearCards}</span>
                  </button>
                </div>
              </div>

              {/* Selected Player Cards Strip */}
              <div className="min-h-[56px] rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] p-2.5 dark:border-[#1E352B] dark:bg-slate-800/60">
                {playerCards.length === 0 ? (
                  <p className="py-1.5 text-center text-xs text-slate-500 dark:text-slate-400">
                    {t.nextMove.needTwoCards}
                  </p>
                ) : (
                  <div className="flex flex-wrap items-center gap-2">
                    {playerCards.map((card, idx) => (
                      <button
                        key={`selected-p-${idx}-${card}`}
                        type="button"
                        onClick={() => handleRemovePlayerCard(idx)}
                        aria-label={t.decisionModel.removeCardAria(card)}
                        className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 bg-[#FBF9F4] px-3 py-1 font-mono text-sm font-bold text-slate-900 transition-transform active:scale-[0.96] hover:border-rose-400 hover:bg-rose-50 hover:text-rose-700 dark:border-[#264236] dark:bg-[#0B1612] dark:text-slate-100 dark:hover:border-rose-500 dark:hover:text-rose-300"
                      >
                        <span>{card}</span>
                        <X className="h-3.5 w-3.5 opacity-60" aria-hidden="true" />
                      </button>
                    ))}
                    {playerCards.length === 1 && (
                      <span className="text-xs text-amber-700 dark:text-amber-400">
                        {t.nextMove.needTwoCards}
                      </span>
                    )}
                  </div>
                )}
              </div>

              {/* Tap-to-add Card Rank Grid */}
              <p className="mt-3 mb-2 text-xs text-slate-500 dark:text-slate-400">
                {t.nextMove.addCardHint}
              </p>
              <div className="grid grid-cols-7 gap-1.5">
                {RANKS.map((r) => {
                  const exhausted = rankUsageCounts[r] >= maxPerRank || playerCards.length >= 21;
                  return (
                    <button
                      key={`add-p-${r}`}
                      type="button"
                      disabled={exhausted}
                      onClick={() => handleAddPlayerCard(r)}
                      className="inline-flex min-h-[44px] items-center justify-center gap-0.5 rounded-lg border border-[#DDD5C4] bg-[#FBF9F4] font-mono text-sm font-bold text-slate-800 transition-transform active:scale-[0.96] hover:border-emerald-600 hover:bg-emerald-50 disabled:cursor-not-allowed disabled:opacity-35 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:hover:border-emerald-500 dark:hover:bg-emerald-950/50"
                    >
                      <Plus className="h-3 w-3 opacity-60" aria-hidden="true" />
                      <span>{r}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Hand Context & Table Rules (collapsible on mobile so Verdict + Cards fit first screen) */}
            <div className="mt-5 border-t border-slate-100 pt-4 sm:mt-6 sm:pt-5 dark:border-[#1E352B]">
              <button
                type="button"
                onClick={() => setMobileRulesOpen((open) => !open)}
                className="flex min-h-[40px] w-full items-center justify-between gap-2 rounded-lg bg-[#F3EFE6] px-3 py-2 text-xs font-semibold text-slate-800 dark:bg-slate-800/70 dark:text-slate-200 lg:hidden"
                aria-expanded={mobileRulesOpen}
              >
                <span>
                  {mobileRulesOpen ? t.nextMove.mobileRulesHide : t.nextMove.mobileRulesShow} (
                  {numDecks}D · {standOnSoft17 ? 'S17' : 'H17'})
                </span>
                <ChevronDown
                  className={`h-4 w-4 text-slate-500 transition-transform ${
                    mobileRulesOpen ? 'rotate-180' : ''
                  }`}
                  aria-hidden="true"
                />
              </button>

              <div className={`${mobileRulesOpen ? 'mt-3 block' : 'hidden'} lg:block`}>
                <h3 className="mb-3 hidden text-xs font-semibold text-slate-800 dark:text-slate-200 lg:block">
                  {t.nextMove.handContextTitle}
                </h3>

                <label className="flex min-h-[44px] cursor-pointer items-start gap-2.5 rounded-lg border border-[#DDD5C4] bg-slate-50/80 p-3 dark:border-[#1E352B] dark:bg-slate-800/50">
                  <input
                    type="checkbox"
                    checked={isSplitHand}
                    onChange={(e) => setIsSplitHand(e.target.checked)}
                    className="mt-0.5 h-4 w-4 accent-emerald-800 dark:accent-emerald-500"
                  />
                  <div>
                    <div className="text-xs font-semibold text-slate-800 dark:text-slate-200">
                      {t.nextMove.splitHandLabel}
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
                      {t.nextMove.splitHandDesc}
                    </div>
                  </div>
                </label>

                <div className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
                  <div>
                    <label className="mb-1 block text-slate-600 dark:text-slate-400">
                      {t.nextMove.decksLabel}
                    </label>
                    <div className="grid grid-cols-4 gap-1 rounded-lg bg-[#E8E1D3] p-1 dark:bg-slate-800/90">
                      {DECK_OPTIONS.map((d) => (
                        <button
                          key={d}
                          type="button"
                          onClick={() => setNumDecks(d)}
                          className={`min-h-[38px] rounded-md font-mono text-xs font-semibold transition-colors ${
                            numDecks === d
                              ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                              : 'text-slate-600 dark:text-slate-400'
                          }`}
                        >
                          {d}D
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <label className="mb-1 block text-slate-600 dark:text-slate-400">
                      {t.nextMove.soft17Label}
                    </label>
                    <div className="grid grid-cols-2 gap-1 rounded-lg bg-[#E8E1D3] p-1 dark:bg-slate-800/90">
                      <button
                        type="button"
                        onClick={() => setStandOnSoft17(true)}
                        className={`min-h-[38px] rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                          standOnSoft17
                            ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        {t.nextMove.s17Btn}
                      </button>
                      <button
                        type="button"
                        onClick={() => setStandOnSoft17(false)}
                        className={`min-h-[38px] rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                          !standOnSoft17
                            ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        {t.nextMove.h17Btn}
                      </button>
                    </div>
                  </div>

                  <div>
                    <label className="mb-1 block text-slate-600 dark:text-slate-400">
                      {t.nextMove.dasLabel}
                    </label>
                    <div className="grid grid-cols-2 gap-1 rounded-lg bg-[#E8E1D3] p-1 dark:bg-slate-800/90">
                      <button
                        type="button"
                        onClick={() => setAllowDas(true)}
                        className={`min-h-[38px] rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                          allowDas
                            ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        {t.nextMove.dasOn}
                      </button>
                      <button
                        type="button"
                        onClick={() => setAllowDas(false)}
                        className={`min-h-[38px] rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                          !allowDas
                            ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        {t.nextMove.dasOff}
                      </button>
                    </div>
                  </div>

                  <div>
                    <label className="mb-1 block text-slate-600 dark:text-slate-400">
                      {t.nextMove.peekLabel}
                    </label>
                    <div className="grid grid-cols-2 gap-1 rounded-lg bg-[#E8E1D3] p-1 dark:bg-slate-800/90">
                      <button
                        type="button"
                        onClick={() => setDealerPeek(true)}
                        className={`min-h-[38px] rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                          dealerPeek
                            ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        {t.nextMove.peekOn}
                      </button>
                      <button
                        type="button"
                        onClick={() => setDealerPeek(false)}
                        className={`min-h-[38px] rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                          !dealerPeek
                            ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        {t.nextMove.peekOff}
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </aside>

        {/* Right Stage: Instant Verdict, Next-Draw Simulator, Legal Action Comparison & Dealer Forecast */}
        <section id="next-move-details" className="min-w-0 lg:col-span-7 flex flex-col gap-6 scroll-mt-4">
          {capacityExceeded && (
            <div
              role="alert"
              className="flex items-center gap-2 rounded-xl border border-[#D4AF37] bg-amber-50 px-4 py-3 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200"
            >
              <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>
                {locale === 'zh-TW'
                  ? `目前所選牌面數量超過 ${numDecks} 副牌的物理上限（每點數最多 ${maxPerRank} 張），請移除多餘手牌或增加牌靴副數。`
                  : `Selected cards exceed the physical limit for ${numDecks} deck(s) (max ${maxPerRank} per rank). Remove extra cards or increase deck count.`}
              </span>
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

          {/* Dominant Focal Anchor: 2.5D Felt Stage + Next-Move Verdict */}
          <div className="table-25d-stage">
            <div className="table-25d-rim rounded-[24px] p-2 sm:rounded-[28px] sm:p-3.5">
              <div className="table-25d-felt-well felt-surface relative overflow-hidden rounded-[18px] px-4 py-5 text-white sm:rounded-[22px] sm:px-7 sm:py-7">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-emerald-200/15 pb-3 text-xs text-emerald-100/90">
                <span className="font-display font-semibold tracking-wide text-amber-200">
                  {t.nextMove.stageTitle}
                </span>
                <span className="font-mono tabular-nums text-emerald-100/80">
                  {numDecks}D · {standOnSoft17 ? 'S17' : 'H17'} · {allowDas ? 'DAS' : 'No DAS'} ·{' '}
                  {dealerPeek ? 'Peek' : 'No-Peek'}
                </span>
              </div>

              <div className="mt-5 grid grid-cols-1 items-center gap-6 md:grid-cols-12">
                {/* Visual Cards on Felt */}
                <div className="md:col-span-5 flex flex-col items-center gap-4">
                  <div className="flex flex-col items-center gap-1.5">
                    <span className="font-mono text-[11px] tracking-wide text-amber-200/90">
                      {t.nextMove.dealerTag} · {dealerUpcard} + ?
                    </span>
                    <div className="flex items-center justify-center pl-4">
                      {previewDealerCards.map((c, idx) => (
                        <PlayingCard
                          key={`nm-d-${idx}-${c.rank ?? 'hidden'}`}
                          card={c}
                          index={idx}
                          totalCards={2}
                          animateDeal={false}
                        />
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-col items-center gap-1.5">
                    <div className="flex min-h-[96px] items-center justify-center pl-4 sm:min-h-[112px]">
                      {previewPlayerCards.length > 0 ? (
                        previewPlayerCards.map((c, idx) => (
                          <PlayingCard
                            key={`nm-p-${idx}-${c.rank}`}
                            card={c}
                            index={idx}
                            totalCards={previewPlayerCards.length}
                            animateDeal={false}
                          />
                        ))
                      ) : (
                        <div className="flex h-22 w-15 items-center justify-center rounded-lg border border-dashed border-emerald-200/35 text-xs text-emerald-100/60 sm:h-28 sm:w-20">
                          ?
                        </div>
                      )}
                    </div>
                    <span className="font-mono text-xs font-semibold text-emerald-100 tabular-nums">
                      {t.nextMove.yourHandTag} ·{' '}
                      {playerCards.length > 0
                        ? `${playerCards.join(' + ')} → ${liveHand.total} (${handTypeLabel})`
                        : '—'}
                    </span>
                  </div>
                </div>

                {/* Next-Move Verdict Card */}
                <div className="md:col-span-7 flex flex-col justify-center rounded-xl border border-amber-200/20 bg-black/25 p-5 backdrop-blur-[2px]">
                  <span className="text-xs font-medium tracking-wide text-amber-200/85">
                    {t.nextMove.verdictHeading}
                  </span>

                  {playerCards.length < 2 ? (
                    <div className="mt-2">
                      <div className="font-display text-xl font-bold text-white">
                        {t.nextMove.needMoreCardsTitle}
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-emerald-100/80">
                        {t.nextMove.needMoreCardsDesc}
                      </p>
                    </div>
                  ) : liveHand.isBust ? (
                    <div className="mt-2">
                      <div className="inline-flex items-center gap-2 rounded-lg border border-rose-300/45 bg-rose-500/25 px-3 py-1.5 text-rose-200">
                        <AlertTriangle className="h-5 w-5" aria-hidden="true" />
                        <span className="font-display text-2xl font-bold">{t.nextMove.bustVerdict}</span>
                      </div>
                      <p className="mt-2.5 text-xs leading-relaxed text-rose-100/90">
                        {t.nextMove.bustSummary}
                      </p>
                    </div>
                  ) : loading && !analysis ? (
                    <p className="mt-3 text-sm text-emerald-100/80">{t.nextMove.calculating}</p>
                  ) : (
                    <>
                      <div className="mt-2.5 flex flex-wrap items-center gap-3">
                        <div
                          className={`inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 ${actionTone.badgeBg} ${actionTone.badgeBorder} ${actionTone.badgeText}`}
                        >
                          <VerdictIcon className="h-5 w-5 shrink-0" aria-hidden="true" />
                          <span className="font-display text-2xl font-bold tracking-tight text-white sm:text-3xl">
                            {liveHand.isNaturalBj
                              ? t.nextMove.naturalBjVerdict
                              : isSplitHand && liveHand.total === 21
                                ? t.nextMove.split21Verdict
                                : recommendedAction
                                  ? formatActionName(recommendedAction, locale)
                                  : '—'}
                          </span>
                        </div>

                        {bestEval && (
                          <span
                            className={`font-mono text-lg font-bold tabular-nums ${
                              bestEval.ev_per_unit >= 0 ? 'text-emerald-300' : 'text-rose-300'
                            }`}
                          >
                            {bestEval.ev_percent >= 0
                              ? `+${bestEval.ev_percent.toFixed(2)}%`
                              : `${bestEval.ev_percent.toFixed(2)}%`}{' '}
                            EV
                          </span>
                        )}
                      </div>

                      {/* Key Probabilities Strip */}
                      {bestEval && (
                        <div className="mt-4 grid grid-cols-4 gap-2 border-t border-white/10 pt-3 font-mono text-xs tabular-nums">
                          <div>
                            <div className="text-[11px] text-emerald-100/65">{t.nextMove.metrics.win}</div>
                            <div className="mt-0.5 font-semibold text-emerald-300">
                              {(bestEval.win_prob * 100).toFixed(1)}%
                            </div>
                          </div>
                          <div>
                            <div className="text-[11px] text-emerald-100/65">{t.nextMove.metrics.push}</div>
                            <div className="mt-0.5 font-semibold text-slate-200">
                              {(bestEval.push_prob * 100).toFixed(1)}%
                            </div>
                          </div>
                          <div>
                            <div className="text-[11px] text-emerald-100/65">{t.nextMove.metrics.loss}</div>
                            <div className="mt-0.5 font-semibold text-rose-300">
                              {(bestEval.loss_prob * 100).toFixed(1)}%
                            </div>
                          </div>
                          <div>
                            <div className="text-[11px] text-emerald-100/65">{t.nextMove.metrics.bust}</div>
                            <div className="mt-0.5 font-semibold text-amber-200">
                              {(bestEval.bust_prob * 100).toFixed(1)}%
                            </div>
                          </div>
                        </div>
                      )}

                      {/* Basic Strategy Rationale & Composition Comparison */}
                      <div className="mt-3 space-y-1.5 text-xs leading-relaxed text-emerald-100/90">
                        {liveHand.isNaturalBj ? (
                          <p>{t.nextMove.naturalBjSummary}</p>
                        ) : isSplitHand && liveHand.total === 21 ? (
                          <p>{t.nextMove.split21Summary}</p>
                        ) : basicAdvice ? (
                          <>
                            <p>
                              <span className="font-semibold text-amber-200">
                                {t.nextMove.basicStrategyMatch}：
                              </span>
                              {formatLocalizedRationale(
                                basicAdvice.hand_category,
                                basicAdvice.player_key,
                                basicAdvice.dealer_upcard,
                                basicAdvice.recommended_action,
                                basicAdvice.rationale,
                                locale,
                              )}
                            </p>
                            {basicAdvice.ideal_action !== basicAdvice.recommended_action && (
                              <p className="text-amber-200/90">
                                {t.nextMove.idealVsFallback(
                                  formatActionName(basicAdvice.ideal_action, locale),
                                  formatActionName(basicAdvice.recommended_action, locale),
                                )}
                              </p>
                            )}
                            {recommendedAction &&
                              basicAdvice.recommended_action !== recommendedAction && (
                                <p className="text-sky-200">{t.nextMove.deckDiffNote}</p>
                              )}
                          </>
                        ) : null}
                      </div>
                    </>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Interactive Next-Draw Simulator ("What happens if I draw another card?") */}
        {playerCards.length >= 2 && !liveHand.isBust && liveHand.total < 21 && (
          <div className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:p-5 dark:border-[#1E352B] dark:bg-[#0B1612]">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.nextMove.simulateNextTitle}
                </h3>
                <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                  {t.nextMove.simulateNextSub}
                </p>
              </div>
              <button
                type="button"
                onClick={handleDrawRandomNextCard}
                className="inline-flex min-h-[42px] w-full items-center justify-center gap-1.5 rounded-lg bg-[#0B3D2E] px-3.5 py-2 text-xs font-semibold text-white transition-transform active:scale-[0.98] hover:bg-[#082E22] dark:bg-[#135A44] dark:hover:bg-[#186E53] sm:w-auto whitespace-nowrap shrink-0"
              >
                <Dices className="h-4 w-4" aria-hidden="true" />
                <span>{t.nextMove.drawRandomBtn}</span>
              </button>
            </div>

            <div className="mt-3.5 grid grid-cols-7 gap-1.5 sm:grid-cols-13">
              {RANKS.map((r) => {
                const exhausted = rankUsageCounts[r] >= maxPerRank;
                return (
                  <button
                    key={`sim-draw-${r}`}
                    type="button"
                    disabled={exhausted}
                    onClick={() => handleAddPlayerCard(r)}
                    className="min-h-[42px] rounded-md border border-[#DDD5C4] bg-[#F3EFE6] font-mono text-xs font-bold text-slate-800 transition-transform active:scale-[0.96] hover:border-emerald-600 hover:bg-emerald-50 hover:text-emerald-900 disabled:cursor-not-allowed disabled:opacity-35 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:hover:border-emerald-500 dark:hover:bg-emerald-950/60"
                  >
                    +{r}
                  </button>
                );
              })}
            </div>

            {playerCards.length > 2 && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-xs text-slate-600 dark:border-[#1E352B] dark:text-slate-400">
                <span className="font-mono tabular-nums">
                  {t.nextMove.historyTrailLabel}：{playerCards.join(' → ')} ({liveHand.total})
                </span>
                <button
                  type="button"
                  onClick={handleUndoLastCard}
                  className="inline-flex min-h-[36px] items-center gap-1 font-medium text-slate-700 hover:text-slate-950 dark:text-slate-300 dark:hover:text-white"
                >
                  <Undo2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{t.nextMove.undoStep}</span>
                </button>
              </div>
            )}
          </div>
        )}

        {/* All Legal Actions Comparison Cards */}
        {effectiveEvaluations.length > 0 && !liveHand.isBust && (
          <div className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:p-6 dark:border-[#1E352B] dark:bg-[#0B1612]">
            <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-100 pb-3 dark:border-[#1E352B]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                {t.nextMove.actionsBreakdownTitle}
              </h3>
              {analysis && (
                <span className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                  {t.decisionModel.methodLabels[analysis.calculation_method]}
                </span>
              )}
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
              {effectiveEvaluations.map((row, idx) => {
                const isBest = idx === 0;
                const Icon = getActionIcon(row.action);
                const evGapPct = bestEval ? (row.ev_per_unit - bestEval.ev_per_unit) * 100 : 0;

                return (
                  <div
                    key={row.action}
                    className={`rounded-xl border p-4 transition-colors ${
                      isBest
                        ? 'border-emerald-300 bg-emerald-50/60 dark:border-emerald-700/70 dark:bg-emerald-950/30'
                        : 'border-[#DDD5C4] bg-slate-50/50 dark:border-[#1E352B] dark:bg-slate-800/35'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Icon
                          className={`h-4 w-4 ${
                            isBest
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-slate-500 dark:text-slate-400'
                          }`}
                          aria-hidden="true"
                        />
                        <span className="font-sans text-sm font-bold text-slate-900 dark:text-slate-100">
                          {formatActionName(row.action, locale)}
                        </span>
                      </div>
                      <span
                        className={`font-mono text-xs font-semibold tabular-nums ${
                          isBest
                            ? 'text-emerald-700 dark:text-emerald-400'
                            : 'text-slate-500 dark:text-slate-400'
                        }`}
                      >
                        {isBest
                          ? t.nextMove.optimalBadge
                          : `${t.nextMove.evGapPrefix} ${evGapPct.toFixed(2)}%`}
                      </span>
                    </div>

                    <div className="mt-3 grid grid-cols-5 gap-1.5 font-mono text-xs tabular-nums">
                      <div>
                        <div className="text-[11px] text-slate-500 dark:text-slate-400">EV</div>
                        <div
                          className={`font-bold ${
                            row.ev_percent >= 0
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-rose-600 dark:text-rose-400'
                          }`}
                        >
                          {row.ev_percent >= 0
                            ? `+${row.ev_percent.toFixed(2)}%`
                            : `${row.ev_percent.toFixed(2)}%`}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-500 dark:text-slate-400">
                          {t.nextMove.metrics.win}
                        </div>
                        <div className="font-semibold text-slate-800 dark:text-slate-200">
                          {(row.win_prob * 100).toFixed(1)}%
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-500 dark:text-slate-400">
                          {t.nextMove.metrics.push}
                        </div>
                        <div className="font-semibold text-slate-800 dark:text-slate-200">
                          {(row.push_prob * 100).toFixed(1)}%
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-500 dark:text-slate-400">
                          {t.nextMove.metrics.loss}
                        </div>
                        <div className="font-semibold text-slate-800 dark:text-slate-200">
                          {(row.loss_prob * 100).toFixed(1)}%
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-500 dark:text-slate-400">
                          {t.nextMove.metrics.bust}
                        </div>
                        <div className="font-semibold text-slate-800 dark:text-slate-200">
                          {(row.bust_prob * 100).toFixed(1)}%
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Dealer Outcome Forecast */}
        {analysis && dealerDistEntries.length > 0 && (
          <div className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:p-6 dark:border-[#1E352B] dark:bg-[#0B1612]">
            <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-100 pb-3 dark:border-[#1E352B]">
              <div>
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.nextMove.dealerRiskTitle}
                </h3>
                <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                  {t.nextMove.dealerRiskSub}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 font-mono text-xs tabular-nums sm:gap-3">
                <span className="font-semibold text-rose-600 dark:text-rose-400">
                  {t.nextMove.dealerBustChance} {(dealerBustProb * 100).toFixed(1)}%
                </span>
                <span aria-hidden="true" className="text-slate-300 dark:text-slate-700">
                  ·
                </span>
                <span className="text-slate-600 dark:text-slate-300">
                  {t.nextMove.dealerStrongChance} {((1 - dealerBustProb) * 100).toFixed(1)}%
                </span>
              </div>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              {dealerDistEntries.map((item) => {
                const pct = item.prob * 100;
                const isBust = item.key === 'Bust';
                return (
                  <div key={item.key} className="flex items-center gap-3 text-xs">
                    <span className="w-16 shrink-0 font-medium text-slate-700 dark:text-slate-300">
                      {item.label}
                    </span>
                    <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-[#E8E1D3] dark:bg-[#142720]">
                      <div
                        style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                        className={`h-full rounded-full ${
                          isBust
                            ? 'bg-rose-500 dark:bg-rose-400'
                            : 'bg-emerald-700 dark:bg-emerald-500'
                        }`}
                      />
                    </div>
                    <span className="w-12 shrink-0 text-right font-mono font-semibold text-slate-800 dark:text-slate-200 tabular-nums">
                      {pct.toFixed(1)}%
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}
        </section>
      </div>

      {/* Synchronized AI Models vs Oracle Comparison & Offline Held-Out Benchmarks */}
      {playerCards.length >= 2 && !capacityExceeded && (
        <NextMoveModelComparison
          data={comparison}
          loading={comparisonLoading}
          error={comparisonError}
        />
      )}
    </div>
  );
}
