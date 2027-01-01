import { useCallback, useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { runMonteCarloSimulation } from '../api/client';
import { usePreferences } from '../contexts/PreferencesContext';
import type { MonteCarloResponse, StrategyMode } from '../types/blackjack';

interface MonteCarloViewProps {
  runSignal: number;
}

export function MonteCarloView({ runSignal }: MonteCarloViewProps) {
  const { isDark, t } = usePreferences();
  const [numTrials, setNumTrials] = useState<number>(5000);
  const [numDecks, setNumDecks] = useState<number>(6);
  const [penetration, setPenetration] = useState<number>(0.75);
  const [standOnSoft17, setStandOnSoft17] = useState<boolean>(true);
  const [payoutRatio, setPayoutRatio] = useState<number>(1.5);
  const [strategyMode, setStrategyMode] = useState<StrategyMode>('hilo_spread');
  const [hiloMaxSpread, setHiloMaxSpread] = useState<number>(8);
  const [initialBankroll, setInitialBankroll] = useState<number>(10000);
  const [kellyFraction, setKellyFraction] = useState<number>(0.5);
  const [seedInput, setSeedInput] = useState<string>('2026');

  const [result, setResult] = useState<MonteCarloResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const executeSimulation = useCallback(async () => {
    setLoading(true);
    setError(null);
    const parsedSeed = seedInput.trim() === '' ? null : Number.parseInt(seedInput.trim(), 10);
    if (seedInput.trim() !== '' && Number.isNaN(parsedSeed)) {
      setError(t.monteCarlo.errors.invalidSeed);
      setLoading(false);
      return;
    }

    try {
      const data = await runMonteCarloSimulation({
        num_trials: numTrials,
        num_decks: numDecks,
        penetration,
        stand_on_soft_17: standOnSoft17,
        blackjack_payout_ratio: payoutRatio,
        allow_double_after_split: true,
        strategy_mode: strategyMode,
        bet_unit: 100.0,
        seed: parsedSeed,
        hilo_max_spread: hiloMaxSpread,
        initial_bankroll: initialBankroll,
        kelly_fraction: kellyFraction,
      });
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.monteCarlo.errors.failed);
    } finally {
      setLoading(false);
    }
  }, [
    hiloMaxSpread,
    initialBankroll,
    kellyFraction,
    numDecks,
    numTrials,
    payoutRatio,
    penetration,
    seedInput,
    standOnSoft17,
    strategyMode,
    t.monteCarlo.errors.failed,
    t.monteCarlo.errors.invalidSeed,
  ]);

  useEffect(() => {
    void executeSimulation();
  }, [runSignal]);

  const gridStroke = isDark ? '#1e293b' : '#e2e8f0';
  const tickFill = isDark ? '#94a3b8' : '#64748b';
  const upcardTickFill = isDark ? '#cbd5e1' : '#334155';
  const refStroke = isDark ? '#475569' : '#94a3b8';
  const lineStroke = isDark ? '#34d399' : '#0f5132';
  const bankrollLineStroke = isDark ? '#fbbf24' : '#b45309';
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

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:gap-8">
      <aside className="min-w-0 lg:col-span-4">
        <div className="rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
          <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
            {t.monteCarlo.title}
          </h2>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            {t.monteCarlo.subtitle}
          </p>

          <div className="mt-5 flex flex-col gap-5 text-sm">
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <label htmlFor="mc-trials" className="font-medium text-slate-700 dark:text-slate-300">
                  {t.monteCarlo.trials}
                </label>
                <span className="font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums">
                  {numTrials.toLocaleString()}
                </span>
              </div>
              <input
                id="mc-trials"
                type="range"
                min={500}
                max={25000}
                step={500}
                value={numTrials}
                onChange={(e) => setNumTrials(Number(e.target.value))}
                className="w-full accent-emerald-800 dark:accent-emerald-500"
              />
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <label htmlFor="mc-penetration" className="font-medium text-slate-700 dark:text-slate-300">
                  {t.monteCarlo.penetration}
                </label>
                <span className="font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums">
                  {Math.round(penetration * 100)}%
                </span>
              </div>
              <input
                id="mc-penetration"
                type="range"
                min={0.35}
                max={0.9}
                step={0.05}
                value={penetration}
                onChange={(e) => setPenetration(Number(e.target.value))}
                className="w-full accent-emerald-800 dark:accent-emerald-500"
              />
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                {t.monteCarlo.decksInShoe}
              </label>
              <div className="grid grid-cols-5 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                {[1, 2, 4, 6, 8].map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => setNumDecks(d)}
                    className={`min-h-[40px] rounded-md py-1.5 font-mono text-xs font-medium transition-colors ${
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

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                {t.monteCarlo.strategyPolicy}
              </label>
              <select
                value={strategyMode}
                onChange={(e) => setStrategyMode(e.target.value as StrategyMode)}
                className="min-h-[42px] w-full rounded-lg border border-slate-300 bg-mc-ivory px-3 py-2 text-sm text-slate-900 focus:border-emerald-700 focus:outline-none dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:focus:border-emerald-500"
              >
                <option value="hilo_spread">{t.monteCarlo.policies.hilo_spread}</option>
                <option value="basic_strategy">{t.monteCarlo.policies.basic_strategy}</option>
                <option value="mimic_dealer">{t.monteCarlo.policies.mimic_dealer}</option>
                <option value="never_bust">{t.monteCarlo.policies.never_bust}</option>
              </select>
            </div>

            {strategyMode === 'hilo_spread' && (
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  {t.monteCarlo.hiloSpreadLabel}
                </label>
                <div className="grid grid-cols-4 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                  {[4, 8, 12, 16].map((spread) => (
                    <button
                      key={spread}
                      type="button"
                      onClick={() => setHiloMaxSpread(spread)}
                      className={`min-h-[40px] rounded-md py-1.5 font-mono text-xs font-medium transition-colors ${
                        hiloMaxSpread === spread
                          ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                          : 'text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      1–{spread}x
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                {t.monteCarlo.initialBankrollLabel}
              </label>
              <div className="grid grid-cols-4 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                {[2500, 5000, 10000, 25000].map((amt) => (
                  <button
                    key={amt}
                    type="button"
                    onClick={() => setInitialBankroll(amt)}
                    className={`min-h-[40px] rounded-md py-1.5 font-mono text-xs font-medium transition-colors ${
                      initialBankroll === amt
                        ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    ${amt >= 1000 ? `${amt / 1000}k` : amt}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                {t.monteCarlo.kellyFractionLabel}
              </label>
              <div className="grid grid-cols-3 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                {(
                  [
                    [0.25, t.monteCarlo.kellyOptions.quarter],
                    [0.5, t.monteCarlo.kellyOptions.half],
                    [1.0, t.monteCarlo.kellyOptions.full],
                  ] as const
                ).map(([frac, label]) => (
                  <button
                    key={frac}
                    type="button"
                    onClick={() => setKellyFraction(frac)}
                    className={`min-h-[40px] rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                      kellyFraction === frac
                        ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  {t.monteCarlo.soft17Rule}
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
                    S17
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
                    H17
                  </button>
                </div>
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  {t.monteCarlo.bjPayout}
                </label>
                <div className="grid grid-cols-2 gap-1 rounded-lg bg-mc-linen p-1 dark:bg-slate-800/90">
                  <button
                    type="button"
                    onClick={() => setPayoutRatio(1.5)}
                    className={`min-h-[40px] rounded-md py-1.5 font-mono text-xs font-medium transition-colors ${
                      payoutRatio === 1.5
                        ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    3:2
                  </button>
                  <button
                    type="button"
                    onClick={() => setPayoutRatio(1.2)}
                    className={`min-h-[40px] rounded-md py-1.5 font-mono text-xs font-medium transition-colors ${
                      payoutRatio === 1.2
                        ? 'bg-mc-ivory text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    6:5
                  </button>
                </div>
              </div>
            </div>

            <div>
              <label htmlFor="mc-seed" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                {t.monteCarlo.rngSeed}
              </label>
              <input
                id="mc-seed"
                type="text"
                value={seedInput}
                onChange={(e) => setSeedInput(e.target.value)}
                placeholder={t.monteCarlo.seedPlaceholder}
                className="w-full rounded-lg border border-slate-300 bg-mc-ivory px-3 py-2 font-mono text-sm text-slate-900 focus:border-emerald-700 focus:outline-none dark:border-[#264236] dark:bg-[#142720] dark:text-slate-100 dark:placeholder:text-slate-500 dark:focus:border-emerald-500"
              />
            </div>

            <button
              type="button"
              disabled={loading}
              onClick={() => void executeSimulation()}
              className="min-h-[44px] w-full rounded-lg bg-mc-pine px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-[#082E22] disabled:bg-slate-300 dark:bg-mc-pine-light dark:hover:bg-[#186E53] dark:disabled:bg-slate-800 dark:disabled:text-slate-500 whitespace-nowrap"
            >
              {loading ? t.monteCarlo.runningBtn : t.monteCarlo.runBtn}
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
            <div className="grid grid-cols-2 gap-4 border-b border-mc-border pb-6 sm:grid-cols-4 sm:gap-6 dark:border-mc-border-dark">
              <div>
                <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                  {t.monteCarlo.kpi.ev}
                </p>
                <p
                  className={`mt-1 font-mono text-2xl font-semibold tabular-nums ${
                    result.ev_percent >= 0
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : 'text-mc-crimson dark:text-rose-400'
                  }`}
                >
                  {result.ev_percent >= 0 ? `+${result.ev_percent.toFixed(2)}%` : `${result.ev_percent.toFixed(2)}%`}
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                  {t.monteCarlo.kpi.roiSub(result.roi_percent, result.avg_bet)}
                </p>
              </div>

              <div>
                <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                  {t.monteCarlo.kpi.ci95}
                </p>
                <p className="mt-1 font-mono text-lg font-semibold text-slate-900 dark:text-slate-50 tabular-nums">
                  [{result.ci_95_low_percent.toFixed(2)}%, {result.ci_95_high_percent.toFixed(2)}%]
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                  {t.monteCarlo.kpi.se(result.std_error_percent.toFixed(2))}
                </p>
              </div>

              <div>
                <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                  {t.monteCarlo.kpi.wpl}
                </p>
                <p className="mt-1 font-mono text-lg font-semibold text-slate-900 dark:text-slate-50 tabular-nums">
                  {(result.win_rate * 100).toFixed(1)}% / {(result.push_rate * 100).toFixed(1)}% /{' '}
                  {(result.loss_rate * 100).toFixed(1)}%
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                  {t.monteCarlo.kpi.unitNet}
                  {result.total_net_profit >= 0
                    ? `+$${result.total_net_profit.toFixed(0)}`
                    : `-$${Math.abs(result.total_net_profit).toFixed(0)}`}
                </p>
              </div>

              <div>
                <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                  {t.monteCarlo.kpi.bjBust}
                </p>
                <p className="mt-1 font-mono text-lg font-semibold text-slate-900 dark:text-slate-50 tabular-nums">
                  {(result.blackjack_rate * 100).toFixed(2)}% / {(result.bust_rate * 100).toFixed(1)}%
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                  {result.num_decks}D · {result.stand_on_soft_17 ? 'S17' : 'H17'} ·{' '}
                  {result.blackjack_payout_ratio === 1.5 ? '3:2' : '6:5'}
                </p>
              </div>
            </div>

            {/* Bankroll, Risk of Ruin & Kelly Sizing Panel */}
            <div className="rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
              <h3 className="mb-4 font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                {t.monteCarlo.riskPanel.title}
              </h3>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 sm:gap-6">
                <div>
                  <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                    {t.monteCarlo.riskPanel.finalBankroll}
                  </p>
                  <p
                    className={`mt-1 font-mono text-xl font-semibold tabular-nums ${
                      result.final_bankroll >= result.initial_bankroll
                        ? 'text-emerald-700 dark:text-emerald-400'
                        : 'text-rose-600 dark:text-rose-400'
                    }`}
                  >
                    ${result.final_bankroll.toLocaleString()}
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                    {t.monteCarlo.riskPanel.peakMin(result.peak_bankroll, result.min_bankroll)}
                  </p>
                </div>

                <div>
                  <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                    {t.monteCarlo.riskPanel.ror}
                  </p>
                  <p
                    className={`mt-1 font-mono text-xl font-semibold tabular-nums ${
                      result.risk_of_ruin_percent <= 5
                        ? 'text-emerald-700 dark:text-emerald-400'
                        : result.risk_of_ruin_percent <= 25
                          ? 'text-amber-600 dark:text-amber-400'
                          : 'text-rose-600 dark:text-rose-400'
                    }`}
                  >
                    {result.risk_of_ruin_percent.toFixed(2)}%
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                    {t.monteCarlo.riskPanel.maxDrawdown(result.max_drawdown_percent, result.bankroll_ruined)}
                  </p>
                </div>

                <div>
                  <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                    {t.monteCarlo.riskPanel.kellyFull}
                  </p>
                  <p className="mt-1 font-mono text-xl font-semibold text-slate-900 dark:text-slate-50 tabular-nums">
                    {result.kelly_full_percent.toFixed(2)}%
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                    {t.monteCarlo.riskPanel.kellyRec(result.kelly_recommended_bet, result.kelly_fraction)}
                  </p>
                </div>

                <div>
                  <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                    {t.monteCarlo.riskPanel.avgBet}
                  </p>
                  <p className="mt-1 font-mono text-xl font-semibold text-slate-900 dark:text-slate-50 tabular-nums">
                    ${result.avg_bet.toFixed(0)}
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
                    {t.monteCarlo.riskPanel.spreadSummary(result.strategy_mode, result.hilo_max_spread)}
                  </p>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
              <div className="min-w-0 rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
                <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
                  <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                    {t.monteCarlo.chart1Title}
                  </h3>
                  <span className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                    {t.monteCarlo.chart1Sub(result.num_trials)}
                  </span>
                </div>

                <div className="h-[240px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={result.convergence} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                      <XAxis
                        dataKey="trial"
                        tick={{ fontSize: 11, fill: tickFill }}
                        tickFormatter={(v: number) => `${v}`}
                      />
                      <YAxis
                        tick={{ fontSize: 11, fill: tickFill }}
                        tickFormatter={(v: number) => `${v.toFixed(1)}%`}
                      />
                      <ReferenceLine y={0} stroke={refStroke} strokeDasharray="4 4" />
                      <Tooltip
                        contentStyle={tooltipContentStyle}
                        labelStyle={tooltipLabelStyle}
                        formatter={(value) => [`${Number(value ?? 0).toFixed(3)}%`, t.monteCarlo.chart1TooltipName]}
                        labelFormatter={(label) => t.monteCarlo.chart1TooltipLabel(Number(label ?? 0))}
                      />
                      <Line
                        type="monotone"
                        dataKey="ev_percent"
                        stroke={lineStroke}
                        strokeWidth={2.2}
                        dot={false}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="min-w-0 rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
                <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
                  <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                    {t.monteCarlo.chartBankrollTitle}
                  </h3>
                  <span className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                    {t.monteCarlo.chartBankrollSub(result.initial_bankroll)}
                  </span>
                </div>

                <div className="h-[240px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={result.convergence} margin={{ top: 8, right: 16, left: 4, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                      <XAxis
                        dataKey="trial"
                        tick={{ fontSize: 11, fill: tickFill }}
                        tickFormatter={(v: number) => `${v}`}
                      />
                      <YAxis
                        tick={{ fontSize: 11, fill: tickFill }}
                        tickFormatter={(v: number) => `$${(v / 1000).toFixed(1)}k`}
                      />
                      <ReferenceLine y={result.initial_bankroll} stroke={refStroke} strokeDasharray="4 4" />
                      <Tooltip
                        contentStyle={tooltipContentStyle}
                        labelStyle={tooltipLabelStyle}
                        formatter={(value) => [
                          `$${Number(value ?? 0).toLocaleString()}`,
                          t.monteCarlo.chartBankrollTooltipName,
                        ]}
                        labelFormatter={(label) => t.monteCarlo.chart1TooltipLabel(Number(label ?? 0))}
                      />
                      <Line
                        type="monotone"
                        dataKey="bankroll"
                        stroke={bankrollLineStroke}
                        strokeWidth={2.2}
                        dot={false}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            <div className="min-w-0 rounded-xl border border-mc-border bg-mc-ivory p-4 sm:p-6 dark:border-mc-border-dark dark:bg-[#0B1612]">
              <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                  {t.monteCarlo.chart2Title}
                </h3>
                <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
                  {t.monteCarlo.chart2Sub}
                </span>
              </div>

              <div className="h-[260px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={result.by_dealer_upcard} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                    <XAxis dataKey="upcard" tick={{ fontSize: 12, fill: upcardTickFill }} />
                    <YAxis
                      tick={{ fontSize: 11, fill: tickFill }}
                      tickFormatter={(v: number) => `${v.toFixed(0)}%`}
                    />
                    <ReferenceLine y={0} stroke={refStroke} />
                    <Tooltip
                      contentStyle={tooltipContentStyle}
                      labelStyle={tooltipLabelStyle}
                      formatter={(value) => [`${Number(value ?? 0).toFixed(2)}%`, t.monteCarlo.chart2TooltipName]}
                      labelFormatter={(upcard) => t.monteCarlo.chart2TooltipLabel(String(upcard))}
                    />
                    <Bar dataKey="ev_percent" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                      {result.by_dealer_upcard.map((entry) => (
                        <Cell
                          key={entry.upcard}
                          fill={entry.ev_percent >= 0 ? posFill : negFill}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
