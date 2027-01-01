import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ChevronDown, Info, Plus, ShieldCheck, Trash2, X } from 'lucide-react';
import { analyzeDecisionV11 } from '../api/client';
import { usePreferences } from '../contexts/PreferencesContext';
import {
  formatActionName,
  formatSoftSuffix,
  formatUnseenCardsLabel,
} from '../i18n/translations';
import type {
  CardView,
  DecisionAnalyzeResponse,
  DecisionDeckCount,
  Rank,
} from '../types/blackjack';
import { PlayingCard } from './PlayingCard';

const RANKS: Rank[] = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];
const DECK_OPTIONS: DecisionDeckCount[] = [1, 2, 6, 8];
const PREVIEW_SUITS = ['Spades', 'Hearts', 'Diamonds', 'Clubs'] as const;

interface DecisionModelViewProps {
  runSignal: number;
}

function classifyHandPreview(cards: Rank[]): {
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
  const isNaturalBj = cards.length === 2 && total === 21;
  const val = (r: Rank) =>
    r === 'A' ? 11 : r === 'K' || r === 'Q' || r === 'J' || r === '10' ? 10 : Number(r);
  const isPair = cards.length === 2 && val(cards[0]) === val(cards[1]);
  return { total, isSoft, isPair, isNaturalBj, isBust };
}

export function DecisionModelView({ runSignal }: DecisionModelViewProps) {
  const { isDark, locale, t } = usePreferences();

  const [playerCards, setPlayerCards] = useState<Rank[]>(['10', '6']);
  const [dealerUpcard, setDealerUpcard] = useState<Rank>('10');
  const [numDecks, setNumDecks] = useState<DecisionDeckCount>(1);
  const [knownRemovedCards, setKnownRemovedCards] = useState<Rank[]>([]);

  const [dealerPeek, setDealerPeek] = useState<boolean>(true);
  const [standOnSoft17, setStandOnSoft17] = useState<boolean>(true);
  const [allowDas, setAllowDas] = useState<boolean>(true);

  const [result, setResult] = useState<DecisionAnalyzeResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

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
    for (const r of knownRemovedCards) counts[r] += 1;
    return counts;
  }, [dealerUpcard, knownRemovedCards, playerCards]);

  const maxPerRank = 4 * numDecks;
  const totalSeenCards = playerCards.length + 1 + knownRemovedCards.length;
  const remainingCountPreview = 52 * numDecks - totalSeenCards;
  const livePreviewHand = useMemo(() => classifyHandPreview(playerCards), [playerCards]);

  const executeAnalysis = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await analyzeDecisionV11({
        player_cards: playerCards,
        dealer_upcard: dealerUpcard,
        num_decks: numDecks,
        known_removed_cards: knownRemovedCards,
        rules: {
          stand_on_soft_17: standOnSoft17,
          blackjack_payout_ratio: 1.5,
          allow_double_after_split: allowDas,
          allow_resplit: false,
          split_by_value: true,
          dealer_peek_for_blackjack: dealerPeek,
        },
        calculation_mode: 'auto',
        num_simulations: 10000,
        seed: 2026,
      });
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.decisionModel.errors.failed);
    } finally {
      setLoading(false);
    }
  }, [
    allowDas,
    dealerPeek,
    dealerUpcard,
    knownRemovedCards,
    numDecks,
    playerCards,
    standOnSoft17,
    t.decisionModel.errors.failed,
  ]);

  useEffect(() => {
    void executeAnalysis();
    // Trigger initial run and explicit header CTA re-analysis only.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runSignal]);

  const handleAddPlayerCard = (rank: Rank) => {
    if (playerCards.length >= 21 || rankUsageCounts[rank] >= maxPerRank) return;
    setPlayerCards((prev) => [...prev, rank]);
  };

  const handleReplacePlayerCard = (index: number, nextRank: Rank) => {
    setPlayerCards((prev) => prev.map((c, idx) => (idx === index ? nextRank : c)));
  };

  const handleRemovePlayerCard = (index: number) => {
    if (playerCards.length <= 2) return;
    setPlayerCards((prev) => prev.filter((_, idx) => idx !== index));
  };

  const handleAddRemovedCard = (rank: Rank) => {
    if (rankUsageCounts[rank] >= maxPerRank) return;
    setKnownRemovedCards((prev) => [...prev, rank]);
  };

  const handleRemoveRemovedCard = (index: number) => {
    setKnownRemovedCards((prev) => prev.filter((_, idx) => idx !== index));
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

  const gridStroke = isDark ? '#1e293b' : '#e2e8f0';
  const tickFill = isDark ? '#94a3b8' : '#64748b';
  const labelTickFill = isDark ? '#cbd5e1' : '#334155';
  const refStroke = isDark ? '#475569' : '#94a3b8';
  const posFill = isDark ? '#10b981' : '#059669';
  const negFill = isDark ? '#f43f5e' : '#dc2626';
  const barNeutralFill = isDark ? '#34d399' : '#0f5132';
  const barBustFill = isDark ? '#fb7185' : '#dc2626';
  const tooltipContentStyle = {
    backgroundColor: isDark ? '#0f172a' : '#ffffff',
    borderColor: isDark ? '#334155' : '#e2e8f0',
    borderRadius: '8px',
    color: isDark ? '#f8fafc' : '#0f172a',
    fontSize: '12px',
  };
  const tooltipLabelStyle = { color: isDark ? '#cbd5e1' : '#334155', fontWeight: 600 };

  const chartActions =
    result?.action_evaluations.map((a) => ({
      ...a,
      actionLabel: formatActionName(a.action, locale),
    })) ?? [];

  const chartDealerOutcomes = result
    ? Object.entries(result.dealer_distribution).map(([outcome, probability]) => ({
        outcome,
        outcomeLabel: t.spot.dealerOutcomeLabels[outcome] ?? outcome,
        probability,
      }))
    : [];

  const activeHandLabel = result
    ? t.decisionModel.handClassification[result.hand_type]
    : livePreviewHand.isBust
      ? t.decisionModel.handClassification.bust
      : livePreviewHand.isNaturalBj
        ? t.decisionModel.handClassification.natural_blackjack
        : livePreviewHand.isPair
          ? t.decisionModel.handClassification.pair
          : livePreviewHand.isSoft
            ? t.decisionModel.handClassification.soft
            : t.decisionModel.handClassification.hard;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:gap-8">
      {/* Left Configuration Panel */}
      <aside className="min-w-0 lg:col-span-4">
        <div className="rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
                {t.decisionModel.title}
              </h2>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                {t.decisionModel.subtitle}
              </p>
            </div>
            <span className="font-mono text-xs font-semibold text-emerald-800 dark:text-emerald-400 whitespace-nowrap">
              v1.1
            </span>
          </div>

          <div className="mt-4 flex items-start gap-2 rounded-lg border border-mc-border bg-mc-canvas px-3 py-2 text-[11px] text-slate-600 dark:border-mc-border-dark dark:bg-slate-800/60 dark:text-slate-300">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-700 dark:text-emerald-400" aria-hidden="true" />
            <span>{t.decisionModel.eduNotice}</span>
          </div>

          <div className="mt-5 flex flex-col gap-5 text-sm">
            {/* Player Hand (2+ Cards) */}
            <div>
              <div className="mb-2 flex items-center justify-between text-xs">
                <label className="font-medium text-slate-700 dark:text-slate-300">
                  {t.decisionModel.playerCardsLabel}
                </label>
                <span className="font-mono font-semibold text-emerald-800 dark:text-emerald-400 tabular-nums">
                  {livePreviewHand.total}
                  {livePreviewHand.isSoft ? formatSoftSuffix(locale) : ''} · {activeHandLabel}
                </span>
              </div>

              <div className="flex flex-wrap gap-2">
                {playerCards.map((card, idx) => (
                  <div
                    key={`${idx}-${card}`}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-mc-canvas px-1.5 py-1 dark:border-[#264236] dark:bg-[#142720]"
                  >
                    <select
                      aria-label={`${t.decisionModel.playerCardsLabel} #${idx + 1}`}
                      value={card}
                      onChange={(e) => handleReplacePlayerCard(idx, e.target.value as Rank)}
                      className="bg-transparent font-mono text-xs font-bold text-slate-900 focus:outline-none dark:text-slate-100"
                    >
                      {RANKS.map((r) => (
                        <option key={r} value={r} className="bg-mc-ivory text-slate-900 dark:bg-[#142720] dark:text-slate-100">
                          {r}
                        </option>
                      ))}
                    </select>
                    {playerCards.length > 2 && (
                      <button
                        type="button"
                        onClick={() => handleRemovePlayerCard(idx)}
                        aria-label={t.decisionModel.removeCardAria(card)}
                        className="rounded p-0.5 text-slate-400 transition-colors hover:bg-rose-100 hover:text-rose-700 dark:hover:bg-rose-950/60 dark:hover:text-rose-300"
                      >
                        <X className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                ))}
              </div>

              <p className="mt-2.5 mb-1.5 text-[11px] font-medium text-slate-500 dark:text-slate-400">
                {t.decisionModel.addCardLabel}
              </p>
              <div className="grid grid-cols-7 gap-1.5">
                {RANKS.map((r) => {
                  const exhausted = rankUsageCounts[r] >= maxPerRank || playerCards.length >= 21;
                  return (
                    <button
                      key={r}
                      type="button"
                      disabled={exhausted}
                      onClick={() => handleAddPlayerCard(r)}
                      className="inline-flex min-h-[40px] items-center justify-center gap-0.5 rounded-md border border-mc-border bg-mc-ivory py-1.5 font-mono text-xs font-semibold text-slate-800 transition-transform active:scale-[0.96] hover:border-emerald-600 hover:bg-emerald-50 disabled:cursor-not-allowed disabled:opacity-40 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:hover:border-emerald-500 dark:hover:bg-emerald-950/50"
                    >
                      <Plus className="h-2.5 w-2.5 opacity-65" aria-hidden="true" />
                      {r}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Dealer Upcard (Strictly 1 Card, No Hole Card Input) */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                {t.decisionModel.dealerUpcardLabel}
              </label>
              <div className="grid grid-cols-7 gap-1.5">
                {RANKS.map((r) => {
                  const selected = dealerUpcard === r;
                  const unavailable = !selected && rankUsageCounts[r] >= maxPerRank;
                  return (
                    <button
                      key={r}
                      type="button"
                      disabled={unavailable}
                      onClick={() => setDealerUpcard(r)}
                      className={`min-h-[40px] rounded-md py-1.5 font-mono text-xs font-semibold transition-transform active:scale-[0.96] ${
                        selected
                          ? 'bg-mc-pine text-white shadow-sm dark:bg-emerald-600'
                          : 'border border-mc-border bg-mc-ivory text-slate-700 hover:bg-slate-50 disabled:opacity-40 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-200'
                      }`}
                    >
                      {r}
                    </button>
                  );
                })}
              </div>
              <p className="mt-1.5 flex items-start gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
                <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-700 dark:text-emerald-400" aria-hidden="true" />
                <span>{t.decisionModel.dealerPrivacyHint}</span>
              </p>
            </div>

            {/* Deck Count (Default 1 Deck) */}
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <label className="font-medium text-slate-700 dark:text-slate-300">
                  {t.decisionModel.decksLabel}
                </label>
                <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                  {remainingCountPreview} / {52 * numDecks}
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                {DECK_OPTIONS.map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => setNumDecks(d)}
                    className={`min-h-[40px] rounded-md py-1.5 font-mono text-xs font-semibold transition-colors ${
                      numDecks === d
                        ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                    }`}
                  >
                    {d}D
                  </button>
                ))}
              </div>
            </div>

            {/* Known Removed Cards (Optional) */}
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <label className="font-medium text-slate-700 dark:text-slate-300">
                  {t.decisionModel.removedCardsLabel}
                </label>
                {knownRemovedCards.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setKnownRemovedCards([])}
                    className="inline-flex items-center gap-1 text-[11px] font-medium text-rose-600 hover:text-rose-700 dark:text-rose-400"
                  >
                    <Trash2 className="h-3 w-3" aria-hidden="true" />
                    {t.decisionModel.clearRemoved}
                  </button>
                )}
              </div>

              {knownRemovedCards.length > 0 && (
                <div className="mb-2 flex flex-wrap gap-1.5 rounded-lg border border-mc-border bg-mc-canvas p-2 dark:border-mc-border-dark dark:bg-slate-800/50">
                  {knownRemovedCards.map((r, i) => (
                    <button
                      key={`${i}-${r}`}
                      type="button"
                      onClick={() => handleRemoveRemovedCard(i)}
                      className="inline-flex items-center gap-1 rounded border border-slate-300 bg-mc-ivory px-2 py-0.5 font-mono text-xs font-semibold text-slate-700 transition-colors hover:border-rose-400 hover:text-rose-700 dark:border-[#264236] dark:bg-[#0B1612] dark:text-slate-200 dark:hover:text-rose-300"
                    >
                      {r}
                      <X className="h-3 w-3 opacity-60" aria-hidden="true" />
                    </button>
                  ))}
                </div>
              )}

              <p className="mb-1.5 text-[11px] text-slate-500 dark:text-slate-400">
                {t.decisionModel.addRemovedLabel}
              </p>
              <div className="grid grid-cols-7 gap-1.5">
                {RANKS.map((r) => {
                  const exhausted = rankUsageCounts[r] >= maxPerRank;
                  return (
                    <button
                      key={r}
                      type="button"
                      disabled={exhausted}
                      onClick={() => handleAddRemovedCard(r)}
                      className="min-h-[40px] rounded-md border border-mc-border bg-mc-ivory py-1 font-mono text-xs font-medium text-slate-700 transition-transform active:scale-[0.96] hover:border-slate-400 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-200"
                    >
                      {r}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Rule Toggles */}
            <div className="border-t border-mc-border pt-4 dark:border-mc-border-dark">
              <div className="mb-3 text-xs font-semibold text-slate-700 dark:text-slate-300">
                {t.decisionModel.rulesTitle}
              </div>
              <div className="flex flex-col gap-3">
                <div>
                  <label className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                    {t.decisionModel.peekLabel}
                  </label>
                  <div className="grid grid-cols-2 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                    <button
                      type="button"
                      onClick={() => setDealerPeek(true)}
                      className={`rounded-md py-1.5 text-xs font-medium transition-colors ${
                        dealerPeek
                          ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                          : 'text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {t.decisionModel.peekOn}
                    </button>
                    <button
                      type="button"
                      onClick={() => setDealerPeek(false)}
                      className={`rounded-md py-1.5 text-xs font-medium transition-colors ${
                        !dealerPeek
                          ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                          : 'text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {t.decisionModel.peekOff}
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                      {t.decisionModel.soft17Label}
                    </label>
                    <div className="grid grid-cols-2 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                      <button
                        type="button"
                        onClick={() => setStandOnSoft17(true)}
                        className={`rounded-md py-1.5 text-[11px] font-medium transition-colors ${
                          standOnSoft17
                            ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        S17
                      </button>
                      <button
                        type="button"
                        onClick={() => setStandOnSoft17(false)}
                        className={`rounded-md py-1.5 text-[11px] font-medium transition-colors ${
                          !standOnSoft17
                            ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        H17
                      </button>
                    </div>
                  </div>

                  <div>
                    <label className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                      {t.decisionModel.dasLabel}
                    </label>
                    <div className="grid grid-cols-2 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                      <button
                        type="button"
                        onClick={() => setAllowDas(true)}
                        className={`rounded-md py-1.5 text-[11px] font-medium transition-colors ${
                          allowDas
                            ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        DAS
                      </button>
                      <button
                        type="button"
                        onClick={() => setAllowDas(false)}
                        className={`rounded-md py-1.5 text-[11px] font-medium transition-colors ${
                          !allowDas
                            ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        No DAS
                      </button>
                    </div>
                  </div>
                </div>
              </div>

              <p className="mt-3 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                {t.decisionModel.fixedRulesNote}
              </p>
            </div>

            <button
              type="button"
              disabled={loading}
              onClick={() => void executeAnalysis()}
              className="min-h-[44px] w-full rounded-lg bg-mc-pine px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[#082E22] disabled:bg-slate-300 dark:bg-mc-pine-light dark:hover:bg-[#186E53] dark:disabled:bg-slate-800 dark:disabled:text-slate-500 whitespace-nowrap"
            >
              {loading ? t.decisionModel.analyzingBtn : t.decisionModel.analyzeBtn}
            </button>
          </div>
        </div>
      </aside>

      {/* Main Analytical Stage */}
      <section className="min-w-0 lg:col-span-8 flex flex-col gap-6">
        {error && (
          <div
            role="alert"
            className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900/60 dark:bg-red-950/50 dark:text-rose-200"
          >
            {error}
          </div>
        )}

        {/* 2.5D Tabletop Spot Preview + Recommended Action Hero */}
        <div className="table-25d-stage">
          <div className="table-25d-rim rounded-[24px] p-2 sm:rounded-[28px] sm:p-3.5">
            <div className="table-25d-felt-well felt-surface relative overflow-hidden rounded-[18px] px-4 py-5 text-white sm:rounded-[22px] sm:px-8 sm:py-7">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-emerald-200/15 pb-3 text-xs text-emerald-100/90">
                <span className="font-display font-semibold tracking-wide text-amber-200">
                  {t.decisionModel.tablePreviewTitle}
                </span>
                <span className="font-mono tabular-nums text-emerald-100/80">
                  {numDecks}D · {dealerPeek ? 'Peek' : 'No-Peek'} · {standOnSoft17 ? 'S17' : 'H17'} ·{' '}
                  {allowDas ? 'DAS' : 'No DAS'}
                </span>
              </div>

              <div className="mt-5 grid grid-cols-1 items-center gap-6 md:grid-cols-12">
                {/* Dealer & Player Card Preview */}
                <div className="md:col-span-5 flex flex-col items-center gap-4">
                  <div className="flex flex-col items-center gap-1.5">
                    <span className="font-mono text-[11px] uppercase tracking-wider text-amber-200/90">
                      {t.game.dealerLabel} ({dealerUpcard} + ?)
                    </span>
                    <div className="flex items-center justify-center">
                      {previewDealerCards.map((c, idx) => (
                        <PlayingCard
                          key={`d-${idx}-${c.rank ?? 'hidden'}`}
                          card={c}
                          index={idx}
                          totalCards={2}
                          animateDeal={false}
                        />
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-col items-center gap-1.5">
                    <div className="flex items-center justify-center">
                      {previewPlayerCards.map((c, idx) => (
                        <PlayingCard
                          key={`p-${idx}-${c.rank}`}
                          card={c}
                          index={idx}
                          totalCards={previewPlayerCards.length}
                          animateDeal={false}
                        />
                      ))}
                    </div>
                    <span className="font-mono text-xs font-semibold text-emerald-100 tabular-nums">
                      {playerCards.join(' + ')} → {result ? result.player_total : livePreviewHand.total} ({activeHandLabel})
                    </span>
                  </div>
                </div>

                {/* Recommended Action Summary */}
                <div className="md:col-span-7 flex flex-col justify-center rounded-xl border border-amber-200/20 bg-black/25 p-5 backdrop-blur-[2px]">
                  <span className="text-xs font-medium uppercase tracking-wider text-amber-200/85">
                    {t.decisionModel.recommendedHeading}
                  </span>

                  {result ? (
                    result.recommended_action ? (
                      <>
                        <div className="mt-2 flex flex-wrap items-baseline gap-3">
                          <span className="font-display text-3xl font-bold tracking-tight text-white">
                            {formatActionName(result.recommended_action, locale)}
                          </span>
                          {(() => {
                            const bestEv = result.action_ev[result.recommended_action] ?? 0;
                            const pct = bestEv * 100;
                            return (
                              <span
                                className={`font-mono text-xl font-bold tabular-nums ${
                                  bestEv >= 0 ? 'text-emerald-300' : 'text-rose-300'
                                }`}
                              >
                                {pct >= 0 ? `+${pct.toFixed(2)}%` : `${pct.toFixed(2)}%`} EV
                              </span>
                            );
                          })()}
                        </div>

                        <p className="mt-2 font-mono text-xs text-emerald-100/90">
                          {t.decisionModel.methodLabels[result.calculation_method]}
                        </p>

                        {result.uncertainty && (
                          <p className="mt-1.5 font-mono text-[11px] text-amber-200/90 tabular-nums">
                            {t.decisionModel.uncertaintyNote(
                              result.uncertainty.simulation_count,
                              result.uncertainty.seed,
                              result.uncertainty.max_std_error_percent,
                            )}
                          </p>
                        )}
                      </>
                    ) : (
                      <p className="mt-2 text-sm font-medium text-rose-200">
                        {t.decisionModel.noLegalActions}
                      </p>
                    )
                  ) : (
                    <p className="mt-2 text-sm text-emerald-100/75">
                      {t.decisionModel.analyzingBtn}
                    </p>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>

        {result && (
          <>
            {/* Legal Actions EV & Probability Comparison Table */}
            <div className="rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
              <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-100 pb-3 dark:border-mc-border-dark">
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.decisionModel.actionTableTitle}
                </h3>
                <span className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                  {result.model_name} · {formatUnseenCardsLabel(result.remaining_cards_count, locale)}
                </span>
              </div>

              {result.action_evaluations.length === 0 ? (
                <p className="mt-4 text-sm text-slate-600 dark:text-slate-300">
                  {t.decisionModel.noLegalActions}
                </p>
              ) : (
                <div className="mt-4 overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead>
                      <tr className="border-b border-mc-border text-xs font-medium text-slate-500 dark:border-mc-border-dark dark:text-slate-400">
                        <th className="py-2 pr-3">{t.decisionModel.cols.action}</th>
                        <th className="py-2 pr-3">{t.decisionModel.cols.ev}</th>
                        <th className="py-2 pr-3">{t.decisionModel.cols.wager}</th>
                        <th className="py-2 pr-3">{t.decisionModel.cols.win}</th>
                        <th className="py-2 pr-3">{t.decisionModel.cols.push}</th>
                        <th className="py-2 pr-3">{t.decisionModel.cols.loss}</th>
                        <th className="py-2 pr-3">{t.decisionModel.cols.bust}</th>
                        <th className="py-2">{t.decisionModel.cols.method}</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono text-xs tabular-nums dark:divide-slate-800">
                      {result.action_evaluations.map((row) => {
                        const isBest = row.action === result.recommended_action;
                        return (
                          <tr
                            key={row.action}
                            className={isBest ? 'bg-emerald-50/60 dark:bg-emerald-950/35' : ''}
                          >
                            <td className="py-3 pr-3 font-sans text-sm font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap">
                              {formatActionName(row.action, locale)}
                              {isBest && (
                                <span className="ml-2 font-mono text-[11px] font-semibold uppercase text-emerald-700 dark:text-emerald-400">
                                  {t.spot.optimalTag}
                                </span>
                              )}
                            </td>
                            <td
                              className={`py-3 pr-3 font-semibold whitespace-nowrap ${
                                row.ev_per_unit >= 0
                                  ? 'text-emerald-700 dark:text-emerald-400'
                                  : 'text-mc-crimson dark:text-rose-400'
                              }`}
                            >
                              {row.ev_percent >= 0
                                ? `+${row.ev_percent.toFixed(2)}%`
                                : `${row.ev_percent.toFixed(2)}%`}{' '}
                              <span className="text-[11px] font-normal text-slate-500 dark:text-slate-400">
                                ({row.ev_per_unit >= 0 ? `+${row.ev_per_unit.toFixed(4)}` : row.ev_per_unit.toFixed(4)})
                              </span>
                            </td>
                            <td className="py-3 pr-3 text-slate-700 dark:text-slate-300">
                              {row.expected_wager_units.toFixed(2)}x
                            </td>
                            <td className="py-3 pr-3 text-slate-700 dark:text-slate-300">
                              {(row.win_prob * 100).toFixed(2)}%
                            </td>
                            <td className="py-3 pr-3 text-slate-700 dark:text-slate-300">
                              {(row.push_prob * 100).toFixed(2)}%
                            </td>
                            <td className="py-3 pr-3 text-slate-700 dark:text-slate-300">
                              {(row.loss_prob * 100).toFixed(2)}%
                            </td>
                            <td className="py-3 pr-3 text-slate-700 dark:text-slate-300">
                              {(row.bust_prob * 100).toFixed(2)}%
                            </td>
                            <td className="py-3 text-slate-600 dark:text-slate-400 whitespace-nowrap">
                              {row.method === 'exact'
                                ? t.decisionModel.actionMethodTag.exact
                                : `${t.decisionModel.actionMethodTag.monte_carlo} ±${row.std_error_percent.toFixed(2)}%`}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* Charts */}
            <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
              <div className="min-w-0 rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
                <h3 className="mb-4 font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.decisionModel.chartEvTitle}
                </h3>
                <div className="h-[230px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartActions} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                      <XAxis dataKey="actionLabel" tick={{ fontSize: 11, fill: labelTickFill }} />
                      <YAxis
                        tick={{ fontSize: 11, fill: tickFill }}
                        tickFormatter={(v: number) => `${v.toFixed(0)}%`}
                      />
                      <ReferenceLine y={0} stroke={refStroke} />
                      <Tooltip
                        contentStyle={tooltipContentStyle}
                        labelStyle={tooltipLabelStyle}
                        formatter={(value) => [`${Number(value ?? 0).toFixed(2)}%`, 'EV']}
                      />
                      <Bar dataKey="ev_percent" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                        {chartActions.map((entry) => (
                          <Cell
                            key={entry.action}
                            fill={entry.ev_percent >= 0 ? posFill : negFill}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="min-w-0 rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
                <h3 className="mb-4 font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.decisionModel.chartDealerTitle}
                </h3>
                <div className="h-[230px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartDealerOutcomes} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                      <XAxis dataKey="outcomeLabel" tick={{ fontSize: 11, fill: labelTickFill }} />
                      <YAxis
                        tick={{ fontSize: 11, fill: tickFill }}
                        tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
                      />
                      <Tooltip
                        contentStyle={tooltipContentStyle}
                        labelStyle={tooltipLabelStyle}
                        formatter={(value) => [
                          `${(Number(value ?? 0) * 100).toFixed(2)}%`,
                          t.spot.chart2TooltipName,
                        ]}
                      />
                      <Bar dataKey="probability" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                        {chartDealerOutcomes.map((entry) => (
                          <Cell
                            key={entry.outcome}
                            fill={entry.outcome === 'Bust' ? barBustFill : barNeutralFill}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Structured Decision Explanation */}
            <div className="rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                {t.decisionModel.explanationTitle}
              </h3>

              <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="rounded-lg border border-emerald-200/70 bg-emerald-50/40 p-4 dark:border-emerald-900/50 dark:bg-emerald-950/25">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-emerald-800 dark:text-emerald-400">
                    {t.decisionModel.explanationLabels.whyRec}
                  </h4>
                  <p className="mt-1.5 text-sm leading-relaxed text-slate-700 dark:text-slate-200">
                    {result.explanation.why_recommended}
                  </p>
                </div>

                <div className="rounded-lg border border-mc-border bg-slate-50/60 p-4 dark:border-mc-border-dark dark:bg-slate-800/40">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-300">
                    {t.decisionModel.explanationLabels.whyWorse}
                  </h4>
                  {result.explanation.why_alternatives_worse.length > 0 ? (
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-sm leading-relaxed text-slate-700 dark:text-slate-200">
                      {result.explanation.why_alternatives_worse.map((line, i) => (
                        <li key={i}>{line}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-1.5 text-sm text-slate-500 dark:text-slate-400">—</p>
                  )}
                </div>

                <div className="rounded-lg border border-mc-border bg-slate-50/60 p-4 dark:border-mc-border-dark dark:bg-slate-800/40">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-300">
                    {t.decisionModel.explanationLabels.dealerImpact}
                  </h4>
                  <p className="mt-1.5 text-sm leading-relaxed text-slate-700 dark:text-slate-200">
                    {result.explanation.dealer_upcard_impact}
                  </p>
                </div>

                <div className="rounded-lg border border-mc-border bg-slate-50/60 p-4 dark:border-mc-border-dark dark:bg-slate-800/40">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-300">
                    {t.decisionModel.explanationLabels.handChar}
                  </h4>
                  <p className="mt-1.5 text-sm leading-relaxed text-slate-700 dark:text-slate-200">
                    {result.explanation.player_hand_characteristics}
                  </p>
                </div>
              </div>
            </div>

            {/* Expandable Mathematical Details */}
            <details className="group rounded-xl border border-mc-border bg-mc-ivory p-5 dark:border-mc-border-dark dark:bg-[#0B1612]">
              <summary className="flex cursor-pointer list-none items-center justify-between gap-2 text-sm font-semibold text-slate-800 dark:text-slate-200">
                <span>{t.decisionModel.mathDetailsSummary}</span>
                <ChevronDown className="h-4 w-4 text-slate-500 transition-transform group-open:rotate-180" aria-hidden="true" />
              </summary>

              <div className="mt-4 flex flex-col gap-5 border-t border-slate-100 pt-4 text-xs dark:border-mc-border-dark">
                <div>
                  <h4 className="font-semibold text-slate-700 dark:text-slate-300">
                    {t.decisionModel.mathSections.formula}
                  </h4>
                  <p className="mt-1 font-mono text-slate-900 dark:text-slate-100">
                    {result.ev_formula}
                  </p>
                  <p className="mt-1 leading-relaxed text-slate-600 dark:text-slate-400">
                    {result.ev_basis_note}
                  </p>
                </div>

                <div>
                  <h4 className="mb-2 font-semibold text-slate-700 dark:text-slate-300">
                    {t.decisionModel.mathSections.composition(result.remaining_cards_count)}
                  </h4>
                  <div className="grid grid-cols-5 gap-1.5 sm:grid-cols-10">
                    {(['A', '2', '3', '4', '5', '6', '7', '8', '9', '10/J/Q/K'] as const).map((bucket) => (
                      <div
                        key={bucket}
                        className="rounded-md border border-mc-border bg-mc-canvas px-2 py-1.5 text-center font-mono dark:border-mc-border-dark dark:bg-slate-800/70"
                      >
                        <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">
                          {bucket}
                        </div>
                        <div className="text-xs font-bold text-slate-900 dark:text-slate-100 tabular-nums">
                          {result.remaining_rank_counts[bucket] ?? 0}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div>
                  <h4 className="font-semibold text-slate-700 dark:text-slate-300">
                    {t.decisionModel.mathSections.assumptions}
                  </h4>
                  <ul className="mt-1.5 list-disc space-y-1 pl-4 text-slate-600 dark:text-slate-400">
                    {result.assumptions_and_limits.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </details>
          </>
        )}
      </section>
    </div>
  );
}
