import { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2 } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { fetchModelComparison } from '../../api/modelLab';
import { usePreferences } from '../../contexts/PreferencesContext';
import { getModelLabCopy } from '../../i18n/modelLabTranslations';
import type {
  EvaluationSuiteSummary,
  ModelComparisonResponse,
} from '../../types/modelLab';
import { buildCiBounds, formatNum, formatPct, formatSigned } from '../../utils/modelLabFormat';
import {
  EmptyState,
  ErrorState,
  getChartTheme,
  LoadingState,
  PanelSurface,
} from './ModelLabShared';

interface PerformanceDashboardPanelProps {
  suites: EvaluationSuiteSummary[];
  loadingSuites: boolean;
  suitesError: string | null;
  onRetrySuites: () => void;
}

const CORE_PREFERRED = [
  'sup_ev_regret_combined_strat_v1',
  'sup_regret_weighted_strat_v1',
  'sup_baseline_strat_v1',
  'sup_init_double_dqn_v1.1',
  'double_dqn_v1.1',
  'dqn_mlp_v1.0',
  'tabular_q_v2_compact_split',
  'tabular_q_v1.0',
  'ev_maximizer_dp_v1',
  'basic_strategy_v1',
  'random_ai_v1',
  'Supervised NN (Stratified)',
  'DQN MLP',
  'Tabular Q',
  'EV Maximizer (DP Approx)',
  'Basic Strategy',
  'Random AI',
];

function shortLabel(name: string): string {
  return name.length > 22 ? `${name.slice(0, 20)}…` : name;
}

export function PerformanceDashboardPanel({
  suites,
  loadingSuites,
  suitesError,
  onRetrySuites,
}: PerformanceDashboardPanelProps) {
  const { isDark, locale } = usePreferences();
  const copy = getModelLabCopy(locale);
  const chart = getChartTheme(isDark);

  const [suiteId, setSuiteId] = useState<string>('');
  const [secondarySuiteId, setSecondarySuiteId] = useState<string>('');
  const [allSuiteModels, setAllSuiteModels] = useState<string[]>([]);
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  const [comparison, setComparison] = useState<ModelComparisonResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [retryToken, setRetryToken] = useState(0);

  useEffect(() => {
    if (!suiteId && suites.length > 0) {
      const preferred =
        suites.find((s) => s.suite_id === 'improvement_unseen_v1') ??
        suites.find((s) => s.suite_id === 'regret_first_unseen_v1') ??
        suites[0];
      setSuiteId(preferred.suite_id);
    }
  }, [suiteId, suites]);

  // Load full model list for the selected suite first
  useEffect(() => {
    if (!suiteId) return;
    const controller = new AbortController();
    setComparison(null);
    setAllSuiteModels([]);
    setLoading(true);
    setError(null);
    fetchModelComparison(suiteId, undefined, secondarySuiteId || undefined, controller.signal)
      .then((res) => {
        const names = res.models.map((m) => m.model_name);
        setAllSuiteModels(names);
        setSelectedModels((prev) => {
          const valid = prev.filter((name) => names.includes(name));
          return valid.length > 0 ? valid : names;
        });
        setComparison(res);
      })
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setError(err instanceof Error ? err.message : 'Failed to load evaluation suite');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [suiteId, secondarySuiteId, retryToken]);

  const filteredModels = useMemo(() => {
    if (!comparison) return [];
    const active = selectedModels.length > 0 ? new Set(selectedModels) : null;
    const rows = active
      ? comparison.models.filter((m) => active.has(m.model_name))
      : comparison.models;
    return [...rows].sort(
      (a, b) =>
        (a.regret_summary.mean_regret ?? Number.POSITIVE_INFINITY) -
        (b.regret_summary.mean_regret ?? Number.POSITIVE_INFINITY),
    );
  }, [comparison, selectedModels]);

  const safeFinite = (val: number | null | undefined, fallback = 0): number =>
    typeof val === 'number' && Number.isFinite(val) ? val : fallback;

  const regretChartData = useMemo(
    () =>
      filteredModels.map((m) => {
        const mean = safeFinite(m.regret_summary.mean_regret);
        const low = safeFinite(m.regret_summary.ci_95_low_bootstrap, mean);
        const high = safeFinite(m.regret_summary.ci_95_high_bootstrap, mean);
        return {
          label: shortLabel(m.model_name),
          fullName: m.model_name,
          mean: Number(mean.toFixed(5)),
          errorRange: [Number(Math.max(0, mean - low).toFixed(5)), Number(Math.max(0, high - mean).toFixed(5))],
        };
      }),
    [filteredModels],
  );

  const agreeChartData = useMemo(
    () =>
      filteredModels.map((m) => ({
        label: shortLabel(m.model_name),
        oracleAgree: Number((safeFinite(m.regret_summary.oracle_agreement_rate) * 100).toFixed(2)),
        highRegret: Number((safeFinite(m.regret_summary.high_regret_rate) * 100).toFixed(2)),
      })),
    [filteredModels],
  );

  const exactHybridData = useMemo(
    () =>
      filteredModels.map((m) => ({
        label: shortLabel(m.model_name),
        exact:
          typeof m.exact_vs_hybrid.exact?.mean_regret === 'number' &&
          Number.isFinite(m.exact_vs_hybrid.exact.mean_regret)
            ? Number(m.exact_vs_hybrid.exact.mean_regret.toFixed(5))
            : null,
        hybrid:
          typeof m.exact_vs_hybrid.hybrid_or_mc?.mean_regret === 'number' &&
          Number.isFinite(m.exact_vs_hybrid.hybrid_or_mc.mean_regret)
            ? Number(m.exact_vs_hybrid.hybrid_or_mc.mean_regret.toFixed(5))
            : null,
      })),
    [filteredModels],
  );

  const hasExactHybrid = exactHybridData.some((d) => d.exact !== null || d.hybrid !== null);

  const liveData = useMemo(
    () =>
      filteredModels
        .filter((m) => m.live_reward_validation !== null)
        .map((m) => ({
          label: shortLabel(m.model_name),
          latencyMs: Number(safeFinite(m.live_reward_validation?.avg_inference_latency_ms).toFixed(4)),
          avgReward: Number(safeFinite(m.live_reward_validation?.avg_reward_units).toFixed(4)),
        })),
    [filteredModels],
  );

  const toggleModel = (name: string) => {
    setSelectedModels((prev) =>
      prev.includes(name) ? prev.filter((item) => item !== name) : [...prev, name],
    );
  };

  const selectCore = () => {
    const core = allSuiteModels.filter((n) => CORE_PREFERRED.some((p) => n.includes(p)));
    setSelectedModels(core.length > 0 ? core : allSuiteModels);
  };

  if (loadingSuites) {
    return <LoadingState message={copy.loading} />;
  }

  if (suitesError) {
    return <ErrorState message={suitesError} retryLabel={copy.retry} onRetry={onRetrySuites} />;
  }

  if (suites.length === 0) {
    return <EmptyState message={copy.empty} />;
  }

  return (
    <div className="space-y-6">
      <PanelSurface>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <h3 className="font-display text-lg font-semibold text-mc-ink dark:text-mc-ivory">
            {copy.performance.heading}
          </h3>
          <div className="grid w-full grid-cols-1 gap-3 sm:w-auto sm:grid-cols-2">
            <label className="block text-xs">
              <span className="mb-1 block font-medium text-[#5F564B] dark:text-[#9CB0A6]">
                {copy.performance.suiteLabel}
              </span>
              <select
                value={suiteId}
                onChange={(e) => {
                  const next = e.target.value;
                  setSuiteId(next);
                  if (secondarySuiteId === next) setSecondarySuiteId('');
                }}
                className="min-h-[40px] w-full rounded-lg border border-mc-border bg-mc-canvas px-3 text-xs text-mc-ink focus:outline-none focus:ring-2 focus:ring-mc-gold dark:border-mc-border-dark dark:bg-mc-obsidian dark:text-mc-canvas"
              >
                {suites.map((s) => (
                  <option key={s.suite_id} value={s.suite_id}>
                    {s.label} ({s.model_count})
                  </option>
                ))}
              </select>
            </label>

            <label className="block text-xs">
              <span className="mb-1 block font-medium text-[#5F564B] dark:text-[#9CB0A6]">
                {copy.performance.crossSuiteLabel}
              </span>
              <select
                value={secondarySuiteId}
                onChange={(e) => setSecondarySuiteId(e.target.value)}
                className="min-h-[40px] w-full rounded-lg border border-mc-border bg-mc-canvas px-3 text-xs text-mc-ink focus:outline-none focus:ring-2 focus:ring-mc-gold dark:border-mc-border-dark dark:bg-mc-obsidian dark:text-mc-canvas"
              >
                <option value="">{copy.performance.noneCrossSuite}</option>
                {suites
                  .filter((s) => s.suite_id !== suiteId)
                  .map((s) => (
                    <option key={s.suite_id} value={s.suite_id}>
                      {s.label}
                    </option>
                  ))}
              </select>
            </label>
          </div>
        </div>

        {comparison && (
          <>
            <div className="mt-5 grid grid-cols-2 gap-3 border-t border-mc-linen pt-4 text-xs dark:border-mc-border-dark sm:grid-cols-3 lg:grid-cols-6">
              <div>
                <div className="text-[#695F53] dark:text-[#8FA59A]">{copy.performance.dataset}</div>
                <div className="mt-0.5 font-mono font-medium text-mc-ink dark:text-mc-ivory">
                  {comparison.conditions.dataset_id ?? copy.notProvided} /{' '}
                  {comparison.conditions.dataset_split ?? '—'}
                </div>
              </div>
              <div>
                <div className="text-[#695F53] dark:text-[#8FA59A]">{copy.performance.datasetSeed}</div>
                <div className="mt-0.5 font-mono font-medium text-mc-ink dark:text-mc-ivory">
                  {comparison.conditions.dataset_seed ?? copy.notProvided}
                </div>
              </div>
              <div>
                <div className="text-[#695F53] dark:text-[#8FA59A]">{copy.performance.evalSeed}</div>
                <div className="mt-0.5 font-mono font-medium text-mc-ink dark:text-mc-ivory">
                  {comparison.conditions.eval_seed ?? copy.notProvided}
                </div>
              </div>
              <div>
                <div className="text-[#695F53] dark:text-[#8FA59A]">{copy.performance.evalEpisodes}</div>
                <div className="mt-0.5 font-mono font-medium text-mc-ink dark:text-mc-ivory">
                  {comparison.conditions.eval_episodes?.toLocaleString() ?? copy.notProvided}
                </div>
              </div>
              <div>
                <div className="text-[#695F53] dark:text-[#8FA59A]">{copy.performance.oracle}</div>
                <div className="mt-0.5 font-mono font-medium text-mc-ink dark:text-mc-ivory">
                  {comparison.conditions.oracle_mode ?? copy.notProvided}
                </div>
              </div>
              <div>
                <div className="text-[#695F53] dark:text-[#8FA59A]">{copy.performance.stateSplit}</div>
                <div className="mt-0.5 font-mono font-medium text-mc-ink dark:text-mc-ivory">
                  {comparison.conditions.exact_states ?? '—'} /{' '}
                  {comparison.conditions.hybrid_states ?? '—'}
                </div>
              </div>
            </div>

            <div
              role="status"
              className={`mt-4 flex items-start gap-2.5 rounded-lg border px-3.5 py-2.5 text-xs ${
                comparison.fair_comparison
                  ? 'border-mc-pine/25 bg-mc-pine/6 text-mc-pine dark:border-[#2D9E7A]/35 dark:bg-mc-pine-light/20 dark:text-[#6EE7B7]'
                  : 'border-[#B08D23]/40 bg-mc-gold/10 text-[#6F550F] dark:border-mc-gold-bright/35 dark:bg-mc-gold/12 dark:text-mc-gold-bright'
              }`}
            >
              {comparison.fair_comparison ? (
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              ) : (
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              )}
              <div>
                <div className="font-medium">
                  {comparison.fair_comparison ? copy.performance.fairOk : copy.performance.fairWarn}
                </div>
                {!comparison.fair_comparison && comparison.condition_differences.length > 0 && (
                  <ul className="mt-1 space-y-0.5 font-mono text-[11px]">
                    {comparison.condition_differences.map((diff, i) => (
                      <li key={i}>· {diff}</li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          </>
        )}

        {allSuiteModels.length > 0 && (
          <div className="mt-5 border-t border-mc-linen pt-4 dark:border-mc-border-dark">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-mc-ink dark:text-mc-ivory">
                {copy.performance.selectModelsLabel}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setSelectedModels(allSuiteModels)}
                  className="text-xs font-medium text-mc-pine underline-offset-2 hover:underline dark:text-mc-gold-bright"
                >
                  {copy.performance.selectAll}
                </button>
                <span aria-hidden="true" className="text-[#9E9382]">
                  ·
                </span>
                <button
                  type="button"
                  onClick={selectCore}
                  className="text-xs font-medium text-mc-pine underline-offset-2 hover:underline dark:text-mc-gold-bright"
                >
                  {copy.performance.selectCore}
                </button>
              </div>
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-2 text-xs">
              {allSuiteModels.map((name) => (
                <label
                  key={name}
                  className="inline-flex cursor-pointer items-center gap-1.5 text-[#3A332B] dark:text-[#C7D3CC]"
                >
                  <input
                    type="checkbox"
                    checked={selectedModels.includes(name)}
                    onChange={() => toggleModel(name)}
                    className="h-3.5 w-3.5 accent-[#0B3D2E] dark:accent-[#EAD07A]"
                  />
                  <span className="font-mono text-[11px]">{name}</span>
                </label>
              ))}
            </div>
          </div>
        )}
      </PanelSurface>

      {loading ? (
        <LoadingState message={copy.loading} />
      ) : error ? (
        <ErrorState
          message={error}
          retryLabel={copy.retry}
          onRetry={() => setRetryToken((v) => v + 1)}
        />
      ) : filteredModels.length === 0 ? (
        <EmptyState message={copy.empty} />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <PanelSurface>
              <h4 className="mb-4 text-sm font-semibold text-mc-ink dark:text-mc-ivory">
                {copy.performance.chartRegretTitle}
              </h4>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={regretChartData} margin={{ bottom: 48 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                    <XAxis
                      dataKey="label"
                      angle={-25}
                      textAnchor="end"
                      interval={0}
                      tick={{ fill: chart.tickFill, fontSize: 10 }}
                    />
                    <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} />
                    <Tooltip contentStyle={chart.tooltipStyle} />
                    <Bar dataKey="mean" name="Mean Regret" fill={chart.pine} radius={[3, 3, 0, 0]}>
                      <ErrorBar dataKey="errorRange" width={4} strokeWidth={1.5} stroke={chart.gold} />
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </PanelSurface>

            <PanelSurface>
              <h4 className="mb-4 text-sm font-semibold text-mc-ink dark:text-mc-ivory">
                {copy.performance.chartAgreeTitle}
              </h4>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={agreeChartData} margin={{ bottom: 48 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                    <XAxis
                      dataKey="label"
                      angle={-25}
                      textAnchor="end"
                      interval={0}
                      tick={{ fill: chart.tickFill, fontSize: 10 }}
                    />
                    <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={chart.tooltipStyle} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar
                      dataKey="oracleAgree"
                      name="Oracle Agree (%)"
                      fill={chart.gold}
                      radius={[3, 3, 0, 0]}
                    />
                    <Bar
                      dataKey="highRegret"
                      name="High Regret (%)"
                      fill={chart.crimson}
                      radius={[3, 3, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </PanelSurface>

            {hasExactHybrid && (
              <PanelSurface>
                <h4 className="mb-4 text-sm font-semibold text-mc-ink dark:text-mc-ivory">
                  {copy.performance.chartExactHybridTitle}
                </h4>
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={exactHybridData} margin={{ bottom: 48 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                      <XAxis
                        dataKey="label"
                        angle={-25}
                        textAnchor="end"
                        interval={0}
                        tick={{ fill: chart.tickFill, fontSize: 10 }}
                      />
                      <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} />
                      <Tooltip contentStyle={chart.tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Bar dataKey="exact" name="Exact Regret" fill={chart.pine} radius={[3, 3, 0, 0]} />
                      <Bar
                        dataKey="hybrid"
                        name="Hybrid / MC Regret"
                        fill={chart.gold}
                        radius={[3, 3, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </PanelSurface>
            )}

            {liveData.length > 0 && (
              <PanelSurface>
                <h4 className="mb-4 text-sm font-semibold text-mc-ink dark:text-mc-ivory">
                  {copy.performance.chartLatencyTitle}
                </h4>
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={liveData} margin={{ bottom: 48 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                      <XAxis
                        dataKey="label"
                        angle={-25}
                        textAnchor="end"
                        interval={0}
                        tick={{ fill: chart.tickFill, fontSize: 10 }}
                      />
                      <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} />
                      <Tooltip contentStyle={chart.tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Bar
                        dataKey="latencyMs"
                        name="Avg Latency (ms)"
                        fill={chart.pine}
                        radius={[3, 3, 0, 0]}
                      />
                      <Bar
                        dataKey="avgReward"
                        name="Avg Reward (units)"
                        fill={chart.gold}
                        radius={[3, 3, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </PanelSurface>
            )}
          </div>

          <PanelSurface>
            <h4 className="mb-3 text-sm font-semibold text-mc-ink dark:text-mc-ivory">
              {copy.performance.tableTitle}
            </h4>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[960px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-mc-border text-[#5F564B] dark:border-mc-border-dark dark:text-[#9CB0A6]">
                    <th className="py-2.5 pr-4 font-semibold">{copy.performance.colModel}</th>
                    <th className="py-2.5 pr-3 text-right font-semibold">{copy.performance.colMeanRegret}</th>
                    <th className="py-2.5 pr-3 text-right font-semibold">{copy.performance.colMedianRegret}</th>
                    <th className="py-2.5 pr-3 text-right font-semibold">{copy.performance.colP95Regret}</th>
                    <th className="py-2.5 pr-3 text-right font-semibold">{copy.performance.colCi95}</th>
                    <th className="py-2.5 pr-3 text-right font-semibold">{copy.performance.colAgree}</th>
                    <th className="py-2.5 pr-3 text-right font-semibold">{copy.performance.colAvgReward}</th>
                    <th className="py-2.5 pr-3 text-right font-semibold">{copy.performance.colMaeRmse}</th>
                    <th className="py-2.5 pr-3 text-right font-semibold">{copy.performance.colLatency}</th>
                    <th className="py-2.5 text-right font-semibold">{copy.performance.colExactHybrid}</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-mc-linen dark:divide-mc-border-dark/70">
                  {filteredModels.map((m) => (
                    <tr key={m.model_name}>
                      <td className="py-2.5 pr-4">
                        <div className="font-medium text-mc-ink dark:text-mc-ivory">
                          {m.model_name}
                        </div>
                        <div className="font-mono text-[11px] text-[#695F53] dark:text-[#8FA59A]">
                          {m.model_version}
                        </div>
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono font-semibold tabular-nums">
                        {formatNum(m.regret_summary.mean_regret, 4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {formatNum(m.regret_summary.median_regret, 4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {formatNum(m.regret_summary.p95_regret, 4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono text-[11px] tabular-nums text-[#5F564B] dark:text-[#9CB0A6]">
                        {buildCiBounds(
                          m.regret_summary.ci_95_low_bootstrap,
                          m.regret_summary.ci_95_high_bootstrap,
                          4,
                        )}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {formatPct(m.regret_summary.oracle_agreement_rate, 1)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {formatSigned(m.live_reward_validation?.avg_reward_units, 4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono text-[11px] tabular-nums">
                        {formatNum(m.regret_summary.ev_mae, 4)} /{' '}
                        {formatNum(m.regret_summary.ev_rmse, 4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {m.live_reward_validation?.avg_inference_latency_ms !== undefined &&
                        m.live_reward_validation?.avg_inference_latency_ms !== null
                          ? `${m.live_reward_validation.avg_inference_latency_ms.toFixed(4)} ms`
                          : '—'}
                      </td>
                      <td className="py-2.5 text-right font-mono text-[11px] tabular-nums">
                        {formatNum(m.exact_vs_hybrid.exact?.mean_regret, 4)} /{' '}
                        {formatNum(m.exact_vs_hybrid.hybrid_or_mc?.mean_regret, 4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </PanelSurface>
        </>
      )}
    </div>
  );
}
