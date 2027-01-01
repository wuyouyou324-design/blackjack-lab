import { useCallback, useEffect, useState } from 'react';
import { AlertCircle, Bot, Info, Scale } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { compareAIStrategies } from '../api/client';
import { usePreferences } from '../contexts/PreferencesContext';
import type { AIComparisonResponse, AIType } from '../types/blackjack';

interface AIComparisonViewProps {
  runSignal: number;
}

export function AIComparisonView({ runSignal }: AIComparisonViewProps) {
  const { isDark, locale, t } = usePreferences();
  const [numRounds, setNumRounds] = useState<number>(300);
  const [numDecks, setNumDecks] = useState<number>(1);
  const [standOnSoft17, setStandOnSoft17] = useState<boolean>(true);
  const [payoutRatio, setPayoutRatio] = useState<number>(1.5);
  const [allowDas, setAllowDas] = useState<boolean>(true);
  const [seedInput, setSeedInput] = useState<string>('2026');

  const [result, setResult] = useState<AIComparisonResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const executeBenchmark = useCallback(async () => {
    setLoading(true);
    setError(null);
    const trimmed = seedInput.trim();
    const parsedSeed = trimmed === '' ? null : Number.parseInt(trimmed, 10);
    if (trimmed !== '' && Number.isNaN(parsedSeed)) {
      setError(t.aiBenchmark.errors.invalidSeed);
      setLoading(false);
      return;
    }

    try {
      const data = await compareAIStrategies({
        num_rounds: numRounds,
        num_decks: numDecks,
        penetration: 0.75,
        stand_on_soft_17: standOnSoft17,
        blackjack_payout_ratio: payoutRatio,
        allow_double_after_split: allowDas,
        bet_unit: 100.0,
        seed: parsedSeed,
      });
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.aiBenchmark.errors.failed);
    } finally {
      setLoading(false);
    }
  }, [
    allowDas,
    numDecks,
    numRounds,
    payoutRatio,
    seedInput,
    standOnSoft17,
    t.aiBenchmark.errors.failed,
    t.aiBenchmark.errors.invalidSeed,
  ]);

  useEffect(() => {
    void executeBenchmark();
  }, [runSignal]);

  const gridStroke = isDark ? '#1e293b' : '#e2e8f0';
  const tickFill = isDark ? '#94a3b8' : '#64748b';
  const labelTickFill = isDark ? '#cbd5e1' : '#334155';
  const refStroke = isDark ? '#475569' : '#94a3b8';
  const posFill = isDark ? '#10b981' : '#059669';
  const negFill = isDark ? '#f43f5e' : '#dc2626';
  const tooltipContentStyle = {
    backgroundColor: isDark ? '#0f172a' : '#ffffff',
    borderColor: isDark ? '#334155' : '#e2e8f0',
    borderRadius: '8px',
    color: isDark ? '#f8fafc' : '#0f172a',
    fontSize: '12px',
  };
  const tooltipLabelStyle = { color: isDark ? '#cbd5e1' : '#334155', fontWeight: 600 };

  const getAiLabel = (aiType: string, fallbackName: string): string => {
    const types = t.game.aiMode.aiTypes as Record<string, string>;
    return types[aiType as AIType] ?? fallbackName;
  };

  const getAiShortLabel = (aiType: string, fallbackName: string): string => {
    const shortNames = t.game.aiMode.aiShortNames as Record<string, string>;
    return shortNames[aiType as AIType] ?? fallbackName;
  };

  const evChartData = (result?.strategies ?? []).map((row) => ({
    name: getAiShortLabel(row.ai_type, row.ai_name),
    evPercent: Number(row.average_ev_percent.toFixed(2)),
  }));

  const ratesChartData = (result?.strategies ?? []).map((row) => ({
    name: getAiShortLabel(row.ai_type, row.ai_name),
    winRate: Number((row.win_rate * 100).toFixed(1)),
    lossRate: Number((row.loss_rate * 100).toFixed(1)),
    bustRate: Number((row.bust_rate * 100).toFixed(1)),
  }));

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:gap-8">
      <aside className="min-w-0 lg:col-span-4">
        <div className="rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
          <div className="flex items-center gap-2">
            <Bot className="h-5 w-5 text-emerald-700 dark:text-emerald-400" aria-hidden="true" />
            <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
              {t.aiBenchmark.title}
            </h2>
          </div>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            {t.aiBenchmark.subtitle}
          </p>

          <div className="mt-5 flex flex-col gap-5 text-sm">
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-600 dark:text-slate-300">
                  {t.aiBenchmark.roundsLabel}
                </span>
                <span className="font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                  {numRounds.toLocaleString()}
                </span>
              </div>
              <input
                type="range"
                min={50}
                max={2000}
                step={50}
                value={numRounds}
                onChange={(e) => setNumRounds(Number(e.target.value))}
                className="w-full accent-emerald-700 dark:accent-emerald-500"
              />
            </div>

            <div>
              <span className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-300">
                {t.aiBenchmark.decksLabel}
              </span>
              <div className="grid grid-cols-4 gap-1.5">
                {[1, 2, 4, 6].map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => setNumDecks(d)}
                    className={`rounded-lg border px-2 py-2 text-xs font-semibold transition-colors ${
                      numDecks === d
                        ? 'border-emerald-700 bg-emerald-50 text-emerald-900 dark:border-emerald-500 dark:bg-emerald-950/70 dark:text-emerald-300'
                        : 'border-mc-border text-slate-700 hover:bg-slate-50 dark:border-[#264236] dark:text-slate-300 dark:hover:bg-slate-800'
                    }`}
                  >
                    {d}D
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <span className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-300">
                  {t.aiBenchmark.soft17Label}
                </span>
                <div className="grid grid-cols-2 gap-1">
                  <button
                    type="button"
                    onClick={() => setStandOnSoft17(true)}
                    className={`rounded-lg border px-2 py-2 text-xs font-medium transition-colors ${
                      standOnSoft17
                        ? 'border-emerald-700 bg-emerald-50 text-emerald-900 dark:border-emerald-500 dark:bg-emerald-950/70 dark:text-emerald-300'
                        : 'border-mc-border text-slate-700 dark:border-[#264236] dark:text-slate-300'
                    }`}
                  >
                    S17
                  </button>
                  <button
                    type="button"
                    onClick={() => setStandOnSoft17(false)}
                    className={`rounded-lg border px-2 py-2 text-xs font-medium transition-colors ${
                      !standOnSoft17
                        ? 'border-emerald-700 bg-emerald-50 text-emerald-900 dark:border-emerald-500 dark:bg-emerald-950/70 dark:text-emerald-300'
                        : 'border-mc-border text-slate-700 dark:border-[#264236] dark:text-slate-300'
                    }`}
                  >
                    H17
                  </button>
                </div>
              </div>

              <div>
                <span className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-300">
                  {t.aiBenchmark.bjPayoutLabel}
                </span>
                <div className="grid grid-cols-2 gap-1">
                  <button
                    type="button"
                    onClick={() => setPayoutRatio(1.5)}
                    className={`rounded-lg border px-2 py-2 text-xs font-medium transition-colors ${
                      payoutRatio === 1.5
                        ? 'border-emerald-700 bg-emerald-50 text-emerald-900 dark:border-emerald-500 dark:bg-emerald-950/70 dark:text-emerald-300'
                        : 'border-mc-border text-slate-700 dark:border-[#264236] dark:text-slate-300'
                    }`}
                  >
                    3:2
                  </button>
                  <button
                    type="button"
                    onClick={() => setPayoutRatio(1.2)}
                    className={`rounded-lg border px-2 py-2 text-xs font-medium transition-colors ${
                      payoutRatio === 1.2
                        ? 'border-emerald-700 bg-emerald-50 text-emerald-900 dark:border-emerald-500 dark:bg-emerald-950/70 dark:text-emerald-300'
                        : 'border-mc-border text-slate-700 dark:border-[#264236] dark:text-slate-300'
                    }`}
                  >
                    6:5
                  </button>
                </div>
              </div>
            </div>

            <div>
              <span className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-300">
                {t.aiBenchmark.dasLabel}
              </span>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => setAllowDas(true)}
                  className={`rounded-lg border px-2 py-2 text-xs font-medium transition-colors ${
                    allowDas
                      ? 'border-emerald-700 bg-emerald-50 text-emerald-900 dark:border-emerald-500 dark:bg-emerald-950/70 dark:text-emerald-300'
                      : 'border-mc-border text-slate-700 dark:border-[#264236] dark:text-slate-300'
                  }`}
                >
                  {t.aiBenchmark.dasOn}
                </button>
                <button
                  type="button"
                  onClick={() => setAllowDas(false)}
                  className={`rounded-lg border px-2 py-2 text-xs font-medium transition-colors ${
                    !allowDas
                      ? 'border-emerald-700 bg-emerald-50 text-emerald-900 dark:border-emerald-500 dark:bg-emerald-950/70 dark:text-emerald-300'
                      : 'border-mc-border text-slate-700 dark:border-[#264236] dark:text-slate-300'
                  }`}
                >
                  {t.aiBenchmark.dasOff}
                </button>
              </div>
            </div>

            <div>
              <label
                htmlFor="ai-bench-seed"
                className="mb-1.5 block text-xs font-medium text-slate-600 dark:text-slate-300"
              >
                {t.aiBenchmark.seedLabel}
              </label>
              <input
                id="ai-bench-seed"
                type="text"
                value={seedInput}
                onChange={(e) => setSeedInput(e.target.value)}
                placeholder={t.monteCarlo.seedPlaceholder}
                className="w-full rounded-lg border border-mc-border px-3 py-2 font-mono text-xs text-slate-800 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100"
              />
            </div>

            {error && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-medium text-rose-800 dark:border-rose-800/70 dark:bg-rose-950/50 dark:text-rose-200"
              >
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{error}</span>
              </div>
            )}

            <button
              type="button"
              onClick={() => void executeBenchmark()}
              disabled={loading}
              className="min-h-[44px] w-full rounded-lg bg-mc-pine px-4 py-2.5 text-sm font-semibold text-white transition-transform active:scale-[0.98] hover:bg-[#082E22] disabled:opacity-50 dark:bg-mc-pine-light dark:hover:bg-[#186E53]"
            >
              {loading ? t.aiBenchmark.runningBtn : t.aiBenchmark.runBtn}
            </button>
          </div>
        </div>
      </aside>

      <section className="flex min-w-0 flex-col gap-6 lg:col-span-8">
        {result && (
          <>
            <div className="flex flex-col gap-3 rounded-xl border border-mc-border bg-mc-ivory p-5 dark:border-mc-border-dark dark:bg-[#0B1612]">
              <div className="flex items-start gap-2.5 text-xs font-medium text-emerald-900 dark:text-emerald-300">
                <Scale className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <span>
                  {t.aiBenchmark.pairedNotice(result.seed, result.num_decks, result.num_rounds)}
                </span>
              </div>
              <div className="flex items-start gap-2.5 rounded-lg border border-amber-200/80 bg-amber-50/70 px-3.5 py-2.5 text-xs text-amber-950 dark:border-amber-800/50 dark:bg-amber-950/30 dark:text-amber-200">
                <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-700 dark:text-amber-400" aria-hidden="true" />
                <span>{t.aiBenchmark.winRateCaveat}</span>
              </div>
            </div>

            <div className="overflow-hidden rounded-xl border border-mc-border bg-mc-ivory dark:border-mc-border-dark dark:bg-[#0B1612]">
              <div className="border-b border-mc-border px-6 py-4 dark:border-mc-border-dark">
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.aiBenchmark.tableTitle}
                </h3>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-mc-canvas text-slate-500 dark:bg-slate-800/70 dark:text-slate-400">
                    <tr>
                      <th className="px-4 py-3 font-semibold">{t.aiBenchmark.cols.ai}</th>
                      <th className="px-3 py-3 text-right font-semibold">{t.aiBenchmark.cols.rounds}</th>
                      <th className="px-3 py-3 text-right font-semibold">{t.aiBenchmark.cols.winRate}</th>
                      <th className="px-3 py-3 text-right font-semibold">{t.aiBenchmark.cols.lossRate}</th>
                      <th className="px-3 py-3 text-right font-semibold">{t.aiBenchmark.cols.pushRate}</th>
                      <th className="px-3 py-3 text-right font-semibold">{t.aiBenchmark.cols.bustRate}</th>
                      <th className="px-3 py-3 text-right font-semibold">{t.aiBenchmark.cols.avgEv}</th>
                      <th className="px-3 py-3 text-right font-semibold">{t.aiBenchmark.cols.stdDev}</th>
                      <th className="px-4 py-3 text-right font-semibold">{t.aiBenchmark.cols.netProfit}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {result.strategies.map((row) => {
                      const evPos = row.average_ev_percent >= 0;
                      const netPos = row.total_net_profit >= 0;
                      return (
                        <tr key={row.ai_type} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                          <td className="px-4 py-3.5 font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap">
                            {getAiLabel(row.ai_type, row.ai_name)}
                          </td>
                          <td className="px-3 py-3.5 text-right font-mono tabular-nums text-slate-600 dark:text-slate-300">
                            {row.total_rounds.toLocaleString()}
                          </td>
                          <td className="px-3 py-3.5 text-right font-mono tabular-nums text-slate-700 dark:text-slate-200">
                            {(row.win_rate * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-3.5 text-right font-mono tabular-nums text-slate-700 dark:text-slate-200">
                            {(row.loss_rate * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-3.5 text-right font-mono tabular-nums text-slate-600 dark:text-slate-300">
                            {(row.push_rate * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-3.5 text-right font-mono tabular-nums text-rose-700 dark:text-rose-400">
                            {(row.bust_rate * 100).toFixed(1)}%
                          </td>
                          <td
                            className={`px-3 py-3.5 text-right font-mono font-semibold tabular-nums ${
                              evPos
                                ? 'text-emerald-700 dark:text-emerald-400'
                                : 'text-rose-700 dark:text-rose-400'
                            }`}
                          >
                            {row.average_ev_percent >= 0
                              ? `+${row.average_ev_percent.toFixed(2)}%`
                              : `${row.average_ev_percent.toFixed(2)}%`}
                          </td>
                          <td className="px-3 py-3.5 text-right font-mono tabular-nums text-slate-600 dark:text-slate-300">
                            ±{row.std_dev_percent.toFixed(1)}%
                          </td>
                          <td
                            className={`px-4 py-3.5 text-right font-mono font-semibold tabular-nums ${
                              netPos
                                ? 'text-emerald-700 dark:text-emerald-400'
                                : 'text-rose-700 dark:text-rose-400'
                            }`}
                          >
                            {netPos
                              ? `+$${row.total_net_profit.toFixed(0)}`
                              : `-$${Math.abs(row.total_net_profit).toFixed(0)}`}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
              <div className="min-w-0 rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.aiBenchmark.chartEvTitle}
                </h3>
                <div className="mt-4 h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={evChartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: labelTickFill }} />
                      <YAxis
                        tickFormatter={(val: number) => `${val}%`}
                        tick={{ fontSize: 11, fill: tickFill }}
                      />
                      <Tooltip
                        formatter={(val) => [`${Number(val ?? 0).toFixed(2)}%`, t.aiBenchmark.cols.avgEv]}
                        contentStyle={tooltipContentStyle}
                        labelStyle={tooltipLabelStyle}
                      />
                      <ReferenceLine y={0} stroke={refStroke} />
                      <Bar dataKey="evPercent" radius={[4, 4, 0, 0]}>
                        {evChartData.map((entry) => (
                          <Cell
                            key={entry.name}
                            fill={entry.evPercent >= 0 ? posFill : negFill}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="min-w-0 rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.aiBenchmark.chartRateTitle}
                </h3>
                <div className="mt-4 h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={ratesChartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: labelTickFill }} />
                      <YAxis
                        domain={[0, 100]}
                        tickFormatter={(val: number) => `${val}%`}
                        tick={{ fontSize: 11, fill: tickFill }}
                      />
                      <Tooltip
                        formatter={(val, name) => [`${Number(val ?? 0).toFixed(1)}%`, String(name)]}
                        contentStyle={tooltipContentStyle}
                        labelStyle={tooltipLabelStyle}
                      />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      <Bar
                        dataKey="winRate"
                        name={t.aiBenchmark.cols.winRate}
                        fill={isDark ? '#10b981' : '#059669'}
                        radius={[3, 3, 0, 0]}
                      />
                      <Bar
                        dataKey="lossRate"
                        name={t.aiBenchmark.cols.lossRate}
                        fill={isDark ? '#64748b' : '#94a3b8'}
                        radius={[3, 3, 0, 0]}
                      />
                      <Bar
                        dataKey="bustRate"
                        name={t.aiBenchmark.cols.bustRate}
                        fill={isDark ? '#f43f5e' : '#e11d48'}
                        radius={[3, 3, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-mc-border bg-mc-canvas px-5 py-4 text-xs text-slate-600 dark:border-mc-border-dark dark:bg-slate-900/70 dark:text-slate-300">
              <div className="font-semibold text-slate-800 dark:text-slate-100">
                {t.aiBenchmark.approxDisclosureTitle}
              </div>
              <p className="mt-1 leading-relaxed">{result.approximation_note}</p>
              {locale === 'zh-TW' && (
                <p className="mt-1 leading-relaxed text-slate-500 dark:text-slate-400">
                  說明：EV Maximizer AI 嚴格僅能讀取公開可見牌面資訊推算剩餘牌靴組成（絕不窺視莊家暗牌或未發牌庫），並採馬可夫動態規劃近似 Hit / Stand / Double / Split 期望值，並非指數級窮舉搜尋。
                </p>
              )}
            </div>
          </>
        )}
      </section>
    </div>
  );
}
