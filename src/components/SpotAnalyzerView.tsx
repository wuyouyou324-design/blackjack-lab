import { useCallback, useEffect, useState } from 'react';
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
import { analyzeConditionalSpot } from '../api/client';
import { usePreferences } from '../contexts/PreferencesContext';
import { formatActionName } from '../i18n/translations';
import type { Rank, SpotAnalysisResponse } from '../types/blackjack';

const RANKS: Rank[] = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];

export interface SpotPreset {
  card1: Rank;
  card2: Rank;
  upcard: Rank;
  nonce: number;
}

interface SpotAnalyzerViewProps {
  runSignal: number;
  preset?: SpotPreset | null;
}

export function SpotAnalyzerView({ runSignal, preset = null }: SpotAnalyzerViewProps) {
  const { isDark, locale, t } = usePreferences();
  const [card1, setCard1] = useState<Rank>(preset?.card1 ?? '10');
  const [card2, setCard2] = useState<Rank>(preset?.card2 ?? '6');
  const [upcard, setUpcard] = useState<Rank>(preset?.upcard ?? '10');
  const [numDecks, setNumDecks] = useState<number>(6);
  const [standOnSoft17, setStandOnSoft17] = useState<boolean>(true);
  const [numTrials, setNumTrials] = useState<number>(3000);

  const [result, setResult] = useState<SpotAnalysisResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const runAnalysisFor = useCallback(
    async (c1: Rank, c2: Rank, up: Rank) => {
      setLoading(true);
      setError(null);
      try {
        const data = await analyzeConditionalSpot({
          player_ranks: [c1, c2],
          dealer_upcard_rank: up,
          num_trials: numTrials,
          num_decks: numDecks,
          stand_on_soft_17: standOnSoft17,
          blackjack_payout_ratio: 1.5,
          allow_double_after_split: true,
          seed: 2026,
        });
        setResult(data);
      } catch (err) {
        setError(err instanceof Error ? err.message : t.spot.errors.failed);
      } finally {
        setLoading(false);
      }
    },
    [numDecks, numTrials, standOnSoft17, t.spot.errors.failed],
  );

  const executeAnalysis = useCallback(() => {
    return runAnalysisFor(card1, card2, upcard);
  }, [card1, card2, runAnalysisFor, upcard]);

  useEffect(() => {
    if (preset) {
      setCard1(preset.card1);
      setCard2(preset.card2);
      setUpcard(preset.upcard);
      void runAnalysisFor(preset.card1, preset.card2, preset.upcard);
    }
  }, [preset]);

  useEffect(() => {
    if (!preset) {
      void executeAnalysis();
    }
  }, [runSignal]);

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
    ? Object.entries(result.dealer_outcomes).map(([outcome, probability]) => ({
        outcome,
        outcomeLabel: t.spot.dealerOutcomeLabels[outcome] ?? outcome,
        probability,
      }))
    : [];

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:gap-8">
      <aside className="min-w-0 lg:col-span-4">
        <div className="rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
          <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
            {t.spot.title}
          </h2>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            {t.spot.subtitle}
          </p>

          <div className="mt-5 flex flex-col gap-5 text-sm">
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label htmlFor="spot-c1" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  {t.spot.card1}
                </label>
                <select
                  id="spot-c1"
                  value={card1}
                  onChange={(e) => setCard1(e.target.value as Rank)}
                  className="w-full rounded-lg border border-slate-300 bg-mc-ivory px-2.5 py-2 font-mono text-sm text-slate-900 focus:border-emerald-700 focus:outline-none dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:focus:border-emerald-500"
                >
                  {RANKS.map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label htmlFor="spot-c2" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  {t.spot.card2}
                </label>
                <select
                  id="spot-c2"
                  value={card2}
                  onChange={(e) => setCard2(e.target.value as Rank)}
                  className="w-full rounded-lg border border-slate-300 bg-mc-ivory px-2.5 py-2 font-mono text-sm text-slate-900 focus:border-emerald-700 focus:outline-none dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:focus:border-emerald-500"
                >
                  {RANKS.map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label htmlFor="spot-up" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  {t.spot.dealerUpcard}
                </label>
                <select
                  id="spot-up"
                  value={upcard}
                  onChange={(e) => setUpcard(e.target.value as Rank)}
                  className="w-full rounded-lg border border-slate-300 bg-mc-ivory px-2.5 py-2 font-mono text-sm text-slate-900 focus:border-emerald-700 focus:outline-none dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:focus:border-emerald-500"
                >
                  {RANKS.map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <label htmlFor="spot-trials" className="font-medium text-slate-700 dark:text-slate-300">
                  {t.spot.simulationsPerAction}
                </label>
                <span className="font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums">
                  {numTrials.toLocaleString()}
                </span>
              </div>
              <input
                id="spot-trials"
                type="range"
                min={500}
                max={10000}
                step={500}
                value={numTrials}
                onChange={(e) => setNumTrials(Number(e.target.value))}
                className="w-full accent-emerald-800 dark:accent-emerald-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  {t.spot.decks}
                </label>
                <div className="grid grid-cols-3 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                  {[1, 2, 6].map((d) => (
                    <button
                      key={d}
                      type="button"
                      onClick={() => setNumDecks(d)}
                      className={`min-h-[40px] rounded-md py-1.5 font-mono text-xs font-medium transition-colors ${
                        numDecks === d
                          ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                          : 'text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {d}D
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  {t.spot.soft17Rule}
                </label>
                <div className="grid grid-cols-2 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                  <button
                    type="button"
                    onClick={() => setStandOnSoft17(true)}
                    className={`min-h-[40px] rounded-md py-1.5 text-xs font-medium transition-colors ${
                      standOnSoft17
                        ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    {t.spot.s17Btn}
                  </button>
                  <button
                    type="button"
                    onClick={() => setStandOnSoft17(false)}
                    className={`min-h-[40px] rounded-md py-1.5 text-xs font-medium transition-colors ${
                      !standOnSoft17
                        ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    {t.spot.h17Btn}
                  </button>
                </div>
              </div>
            </div>

            <button
              type="button"
              disabled={loading}
              onClick={() => void executeAnalysis()}
              className="min-h-[44px] w-full rounded-lg bg-mc-pine px-4 py-2 text-sm font-semibold text-white transition-transform active:scale-[0.98] hover:bg-[#082E22] disabled:bg-slate-300 dark:bg-mc-pine-light dark:hover:bg-[#186E53] dark:disabled:bg-slate-800 dark:disabled:text-slate-500 whitespace-nowrap"
            >
              {loading ? t.spot.analyzingBtn : t.spot.analyzeBtn}
            </button>
          </div>
        </div>
      </aside>

      <section className="min-w-0 lg:col-span-8 flex flex-col gap-6">
        {error && (
          <div
            role="alert"
            className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900/60 dark:bg-red-950/50 dark:text-rose-200"
          >
            {error}
          </div>
        )}

        {result && (
          <>
            <div className="rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
              <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-100 pb-3 dark:border-mc-border-dark">
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.spot.tableTitle}
                </h3>
                <span className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                  {t.spot.handLabel} {result.player_cards.join(' + ')} ({result.player_total}
                  {result.player_is_soft ? (locale === 'zh-TW' ? ' 軟牌' : ' Soft') : ''}) · {t.spot.dealerShort}{' '}
                  {result.dealer_upcard}
                </span>
              </div>

              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead>
                    <tr className="border-b border-mc-border text-xs font-medium text-slate-500 dark:border-mc-border-dark dark:text-slate-400">
                      <th className="py-2 pr-4">{t.spot.actionCol}</th>
                      <th className="py-2 pr-4">{t.spot.evCol}</th>
                      <th className="py-2 pr-4">{t.spot.winCol}</th>
                      <th className="py-2 pr-4">{t.spot.pushCol}</th>
                      <th className="py-2">{t.spot.lossCol}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-xs tabular-nums dark:divide-slate-800">
                    {result.action_evaluations.map((row) => {
                      const isOptimal = row.action === result.recommended_action;
                      return (
                        <tr
                          key={row.action}
                          className={isOptimal ? 'bg-emerald-50/50 dark:bg-emerald-950/35' : ''}
                        >
                          <td className="py-3 pr-4 font-sans text-sm font-semibold text-slate-900 dark:text-slate-100">
                            {formatActionName(row.action, locale)}
                            {isOptimal && (
                              <span className="ml-2 font-mono text-[11px] font-semibold uppercase text-emerald-700 dark:text-emerald-400">
                                {t.spot.optimalTag}
                              </span>
                            )}
                          </td>
                          <td
                            className={`py-3 pr-4 font-semibold ${
                              row.ev_percent >= 0
                                ? 'text-emerald-700 dark:text-emerald-400'
                                : 'text-mc-crimson dark:text-rose-400'
                            }`}
                          >
                            {row.ev_percent >= 0 ? `+${row.ev_percent.toFixed(2)}%` : `${row.ev_percent.toFixed(2)}%`}
                          </td>
                          <td className="py-3 pr-4 text-slate-700 dark:text-slate-300">
                            {(row.win_rate * 100).toFixed(1)}%
                          </td>
                          <td className="py-3 pr-4 text-slate-700 dark:text-slate-300">
                            {(row.push_rate * 100).toFixed(1)}%
                          </td>
                          <td className="py-3 text-slate-700 dark:text-slate-300">
                            {(row.loss_rate * 100).toFixed(1)}%
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
              <div className="min-w-0 rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
                <h3 className="mb-4 font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.spot.chart1Title}
                </h3>
                <div className="h-[240px] w-full">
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
                        formatter={(value) => [`${Number(value ?? 0).toFixed(2)}%`, t.spot.chart1TooltipName]}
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
                <h3 className="mb-1 font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.spot.chart2Title}
                </h3>
                <p className="mb-4 text-xs text-slate-500 dark:text-slate-400">
                  {t.spot.chart2Sub}
                </p>
                <div className="h-[240px] w-full">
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
                          `${(Number(value ?? 0) * 100).toFixed(1)}%`,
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
          </>
        )}
      </section>
    </div>
  );
}
