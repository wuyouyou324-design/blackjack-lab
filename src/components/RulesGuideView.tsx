import { useMemo, useState } from 'react';
import { ArrowRight, BookOpen, CheckCircle2, RotateCcw, ShieldAlert, Spade } from 'lucide-react';
import { usePreferences } from '../contexts/PreferencesContext';
import type { CardView, Rank, Suit } from '../types/blackjack';
import { PlayingCard } from './PlayingCard';

const ALL_RANKS: readonly Rank[] = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];
const CYCLE_SUITS: readonly Suit[] = ['Spades', 'Hearts', 'Clubs', 'Diamonds'];

function evaluateBlackjackHand(ranks: readonly Rank[]): {
  total: number;
  isSoft: boolean;
  isBust: boolean;
  isNaturalBlackjack: boolean;
} {
  let total = 0;
  let aces = 0;
  for (const rank of ranks) {
    if (rank === 'A') {
      total += 11;
      aces += 1;
    } else if (rank === 'K' || rank === 'Q' || rank === 'J') {
      total += 10;
    } else {
      total += Number(rank);
    }
  }
  while (total > 21 && aces > 0) {
    total -= 10;
    aces -= 1;
  }
  return {
    total,
    isSoft: aces > 0 && total <= 21,
    isBust: total > 21,
    isNaturalBlackjack: ranks.length === 2 && total === 21,
  };
}

interface RulesGuideViewProps {
  onNavigate: (tab: 'play' | 'strategy') => void;
}

export function RulesGuideView({ onNavigate }: RulesGuideViewProps) {
  const { t } = usePreferences();
  const r = t.rules;

  const [sandboxCards, setSandboxCards] = useState<Rank[]>(['A', '7']);
  const [dealerRuleMode, setDealerRuleMode] = useState<'s17' | 'h17'>('s17');

  const evaluation = useMemo(() => evaluateBlackjackHand(sandboxCards), [sandboxCards]);

  const sandboxCardViews: CardView[] = useMemo(
    () =>
      sandboxCards.map((rank, idx) => ({
        hidden: false,
        rank,
        suit: CYCLE_SUITS[idx % CYCLE_SUITS.length],
      })),
    [sandboxCards],
  );

  const dealerSampleCards: CardView[] = useMemo(
    () => [
      { hidden: false, rank: 'A', suit: 'Hearts' },
      { hidden: false, rank: '6', suit: 'Spades' },
    ],
    [],
  );

  const statusText = useMemo(() => {
    if (sandboxCards.length === 0) return r.sandbox.emptyHint;
    if (evaluation.isBust) return r.sandbox.statusBust;
    if (evaluation.isNaturalBlackjack) return r.sandbox.statusNaturalBj;
    if (evaluation.total === 21) return r.sandbox.status21;
    return evaluation.isSoft ? r.sandbox.statusSoft : r.sandbox.statusHard;
  }, [evaluation, r.sandbox, sandboxCards.length]);

  const handleAddCard = (rank: Rank) => {
    setSandboxCards((prev) => (prev.length >= 8 ? prev : [...prev, rank]));
  };

  const handleRemoveCardAt = (index: number) => {
    setSandboxCards((prev) => prev.filter((_, idx) => idx !== index));
  };

  return (
    <div className="flex min-w-0 flex-col gap-8">
      {/* Intro Hero Banner */}
      <section className="rounded-xl border border-mc-border bg-mc-ivory p-5 sm:p-7 dark:border-mc-border-dark dark:bg-[#0B1612]">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-3xl">
            <h1 className="font-display text-2xl font-bold tracking-tight text-balance text-slate-900 sm:text-3xl dark:text-slate-50">
              {r.heroTitle}
            </h1>
            <p className="mt-2.5 text-sm leading-relaxed text-slate-600 sm:text-base dark:text-slate-300">
              {r.heroSubtitle}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => onNavigate('play')}
              className="inline-flex min-h-[42px] items-center gap-2 rounded-lg bg-mc-pine px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-[#082E22] dark:bg-mc-pine-light dark:hover:bg-[#186E53] whitespace-nowrap shrink-0"
            >
              <Spade className="h-4 w-4" aria-hidden="true" />
              <span>{r.quickActionPlay}</span>
            </button>
            <button
              type="button"
              onClick={() => onNavigate('strategy')}
              className="inline-flex min-h-[42px] items-center gap-2 rounded-lg border border-mc-border bg-mc-canvas px-4 py-2 text-sm font-medium text-slate-800 transition-colors hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:hover:bg-slate-700 whitespace-nowrap shrink-0"
            >
              <BookOpen className="h-4 w-4" aria-hidden="true" />
              <span>{r.quickActionMatrix}</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      </section>

      {/* Section 1: Interactive Hand Value Sandbox + Card Values */}
      <section className="grid grid-cols-1 items-stretch gap-6 lg:grid-cols-12">
        <div className="flex min-w-0 flex-col justify-between gap-5 rounded-xl border border-mc-border bg-mc-ivory p-5 sm:p-6 lg:col-span-8 dark:border-mc-border-dark dark:bg-[#0B1612]">
          <div>
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="font-display text-lg font-semibold text-slate-900 sm:text-xl dark:text-slate-50">
                  {r.sandbox.title}
                </h2>
                <p className="mt-1 text-xs leading-relaxed text-slate-500 sm:text-sm dark:text-slate-400">
                  {r.sandbox.subtitle}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSandboxCards([])}
                className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-mc-border px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-[#264236] dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{r.sandbox.clearBtn}</span>
              </button>
            </div>

            {/* Felt Stage */}
            <div className="felt-surface table-25d-felt-well mt-4 flex flex-col items-center justify-between gap-4 rounded-xl border border-emerald-900/40 px-4 py-5 sm:flex-row sm:px-6">
              <div className="flex min-h-[112px] flex-wrap items-center justify-center gap-1">
                {sandboxCardViews.length === 0 ? (
                  <p className="text-xs font-medium text-emerald-100/80">{r.sandbox.emptyHint}</p>
                ) : (
                  sandboxCardViews.map((card, idx) => (
                    <button
                      key={`${card.rank}-${idx}`}
                      type="button"
                      onClick={() => handleRemoveCardAt(idx)}
                      title={card.rank ?? ''}
                      className="cursor-pointer transition-transform hover:-translate-y-1 focus-visible:outline-2 focus-visible:outline-amber-300"
                    >
                      <PlayingCard
                        card={card}
                        index={idx}
                        totalCards={sandboxCardViews.length}
                        animateDeal={false}
                      />
                    </button>
                  ))
                )}
              </div>

              <div className="flex flex-col items-center sm:items-end">
                <span className="text-xs font-medium text-emerald-100/80">
                  {r.sandbox.totalLabel}
                </span>
                <span
                  className={`mt-1 font-mono text-4xl font-bold tabular-nums ${
                    evaluation.isBust
                      ? 'text-rose-300'
                      : evaluation.isNaturalBlackjack
                        ? 'text-mc-gold-bright'
                        : 'text-white'
                  }`}
                >
                  {sandboxCards.length === 0 ? '—' : evaluation.total}
                </span>
              </div>
            </div>

            <p className="mt-3 text-xs font-medium text-slate-700 sm:text-sm dark:text-slate-200">
              {statusText}
            </p>
          </div>

          <div className="flex flex-col gap-3 border-t border-mc-border pt-4 dark:border-mc-border-dark">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
                {r.sandbox.presetsLabel}:
              </span>
              {r.sandbox.presets.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => setSandboxCards([...preset.cards])}
                  className="min-h-[40px] rounded-md border border-mc-border bg-mc-canvas px-2.5 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-200 dark:hover:bg-slate-700 whitespace-nowrap"
                >
                  {preset.label}
                </button>
              ))}
            </div>

            <div>
              <p className="mb-2 text-xs font-medium text-slate-500 dark:text-slate-400">
                {r.sandbox.addCardLabel}
              </p>
              <div className="flex flex-wrap gap-1.5">
                {ALL_RANKS.map((rank) => (
                  <button
                    key={rank}
                    type="button"
                    onClick={() => handleAddCard(rank)}
                    className="min-h-[40px] min-w-[40px] rounded-lg border border-mc-border bg-mc-ivory px-2.5 py-1.5 font-mono text-xs font-semibold text-slate-800 transition-colors hover:border-emerald-700 hover:bg-emerald-50 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:hover:border-emerald-500 dark:hover:bg-emerald-950/60"
                  >
                    {rank}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Card Values Reference */}
        <div className="flex min-w-0 flex-col justify-between rounded-xl border border-mc-border bg-mc-ivory p-5 sm:p-6 lg:col-span-4 dark:border-mc-border-dark dark:bg-[#0B1612]">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-900 sm:text-xl dark:text-slate-50">
              {r.sandbox.cardValuesTitle}
            </h2>
            <div className="mt-4 divide-y divide-slate-200 dark:divide-slate-800">
              {r.sandbox.cardValues.map((item) => (
                <div key={item.rank} className="py-3.5 first:pt-0 last:pb-0">
                  <div className="font-mono text-sm font-bold text-emerald-800 dark:text-emerald-400">
                    {item.rank}
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-slate-600 sm:text-sm dark:text-slate-300">
                    {item.value}
                  </p>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-6 rounded-lg border border-mc-border bg-mc-canvas p-4 dark:border-mc-border-dark dark:bg-slate-800/60">
            <div className="flex items-start gap-2.5">
              <ShieldAlert
                className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400"
                aria-hidden="true"
              />
              <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                {r.payouts.bustNote}
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Section 2: Round Flow & Dealer S17 vs H17 */}
      <section className="rounded-xl border border-mc-border bg-mc-ivory p-5 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
        <h2 className="font-display text-lg font-semibold text-slate-900 sm:text-xl dark:text-slate-50">
          {r.flow.title}
        </h2>

        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {r.flow.steps.map((st) => (
            <div
              key={st.step}
              className="rounded-lg border border-mc-border bg-slate-50/70 p-4 dark:border-mc-border-dark dark:bg-slate-800/40"
            >
              <div className="font-mono text-xs font-semibold text-emerald-800 dark:text-emerald-400">
                {st.step}. {st.title}
              </div>
              <p className="mt-2 text-xs leading-relaxed text-slate-600 sm:text-sm dark:text-slate-300">
                {st.desc}
              </p>
            </div>
          ))}
        </div>

        {/* Interactive S17 vs H17 comparison */}
        <div className="mt-6 border-t border-mc-border pt-5 dark:border-mc-border-dark">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
            <div className="min-w-0 flex-1">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                {r.flow.dealerRuleTitle}
              </h3>
              <div className="mt-3 inline-grid grid-cols-2 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-[#142720]">
                <button
                  type="button"
                  onClick={() => setDealerRuleMode('s17')}
                  className={`min-h-[40px] rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                    dealerRuleMode === 's17'
                      ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {r.flow.s17Label}
                </button>
                <button
                  type="button"
                  onClick={() => setDealerRuleMode('h17')}
                  className={`min-h-[40px] rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                    dealerRuleMode === 'h17'
                      ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {r.flow.h17Label}
                </button>
              </div>
              <p className="mt-3 text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                {dealerRuleMode === 's17' ? r.flow.s17Desc : r.flow.h17Desc}
              </p>
            </div>

            <div className="felt-surface flex items-center gap-4 rounded-xl border border-emerald-900/40 px-4 py-3.5 shrink-0">
              <div className="flex items-center">
                {dealerSampleCards.map((card, idx) => (
                  <PlayingCard
                    key={`dealer-ex-${idx}`}
                    card={card}
                    index={idx}
                    totalCards={dealerSampleCards.length}
                    animateDeal={false}
                  />
                ))}
              </div>
              <div className="min-w-0">
                <div className="text-xs font-medium text-emerald-100/80">
                  {r.flow.dealerExampleLabel}
                </div>
                <div className="mt-1 font-mono text-sm font-bold text-mc-gold-bright">
                  {dealerRuleMode === 's17' ? r.flow.dealerActionS17 : r.flow.dealerActionH17}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Section 3: Four Player Actions */}
      <section className="rounded-xl border border-mc-border bg-mc-ivory p-5 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
        <h2 className="font-display text-lg font-semibold text-slate-900 sm:text-xl dark:text-slate-50">
          {r.actions.title}
        </h2>
        <p className="mt-1 text-xs text-slate-500 sm:text-sm dark:text-slate-400">
          {r.actions.subtitle}
        </p>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          {r.actions.items.map((item) => (
            <div
              key={item.code}
              className="rounded-lg border border-mc-border bg-slate-50/70 p-4 dark:border-mc-border-dark dark:bg-slate-800/40"
            >
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {item.name}
                </h3>
                <span className="font-mono text-xs font-semibold text-emerald-800 dark:text-emerald-400">
                  {item.code}
                </span>
              </div>
              <p className="mt-1 text-xs font-medium text-slate-500 dark:text-slate-400">
                {item.condition}
              </p>
              <p className="mt-2 text-xs leading-relaxed text-slate-700 sm:text-sm dark:text-slate-300">
                {item.desc}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Section 4: Payouts Table */}
      <section className="rounded-xl border border-mc-border bg-mc-ivory p-5 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
        <h2 className="font-display text-lg font-semibold text-slate-900 sm:text-xl dark:text-slate-50">
          {r.payouts.title}
        </h2>
        <p className="mt-1 text-xs text-slate-500 sm:text-sm dark:text-slate-400">
          {r.payouts.subtitle}
        </p>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-mc-border text-slate-600 dark:border-mc-border-dark dark:text-slate-400">
                <th className="py-2.5 pr-4 font-semibold">{r.payouts.cols.outcome}</th>
                <th className="py-2.5 pr-4 font-semibold">{r.payouts.cols.condition}</th>
                <th className="py-2.5 pr-4 font-semibold">{r.payouts.cols.ratio}</th>
                <th className="py-2.5 font-semibold">{r.payouts.cols.example}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {r.payouts.rows.map((row) => (
                <tr key={row.outcome}>
                  <td className="py-3 pr-4 font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap">
                    {row.outcome}
                  </td>
                  <td className="py-3 pr-4 text-slate-600 dark:text-slate-300">{row.condition}</td>
                  <td className="py-3 pr-4 font-mono font-semibold tabular-nums text-emerald-800 dark:text-emerald-400 whitespace-nowrap">
                    {row.ratio}
                  </td>
                  <td className="py-3 font-mono tabular-nums text-slate-800 dark:text-slate-200 whitespace-nowrap">
                    {row.example}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Section 5: Rule Variants & Lab Terminology */}
      <section className="rounded-xl border border-mc-border bg-mc-ivory p-5 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
        <h2 className="font-display text-lg font-semibold text-slate-900 sm:text-xl dark:text-slate-50">
          {r.variants.title}
        </h2>
        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
          {r.variants.items.map((v) => (
            <div
              key={v.term}
              className="flex items-start gap-3 rounded-lg border border-mc-border bg-slate-50/70 p-4 dark:border-mc-border-dark dark:bg-slate-800/40"
            >
              <CheckCircle2
                className="mt-0.5 h-4 w-4 shrink-0 text-emerald-700 dark:text-emerald-400"
                aria-hidden="true"
              />
              <div>
                <h3 className="font-mono text-sm font-semibold text-slate-900 dark:text-slate-100">
                  {v.term}
                </h3>
                <p className="mt-1 text-xs leading-relaxed text-slate-600 sm:text-sm dark:text-slate-300">
                  {v.desc}
                </p>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
