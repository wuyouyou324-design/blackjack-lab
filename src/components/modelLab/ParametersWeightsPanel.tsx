import { useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Lock } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { usePreferences } from '../../contexts/PreferencesContext';
import { getModelLabCopy } from '../../i18n/modelLabTranslations';
import type {
  ModelParametersResponse,
  NeuralWeightsInspection,
  TabularQInspection,
} from '../../types/modelLab';
import {
  formatBytes,
  formatNum,
  formatPct,
  formatShape,
  formatSigned,
} from '../../utils/modelLabFormat';
import {
  EmptyState,
  ErrorState,
  getChartTheme,
  KeyValueRow,
  LoadingState,
  MetricCell,
  PanelSurface,
} from './ModelLabShared';

interface ParametersWeightsPanelProps {
  data: ModelParametersResponse | null;
  loading: boolean;
  error: string | null;
  network: 'online' | 'target';
  isDqn: boolean;
  onNetworkChange: (network: 'online' | 'target') => void;
  onRetry: () => void;
}

function NeuralWeightsView({
  data,
  network,
  isDqn,
  onNetworkChange,
}: {
  data: NeuralWeightsInspection;
  network: 'online' | 'target';
  isDqn: boolean;
  onNetworkChange: (network: 'online' | 'target') => void;
}) {
  const { isDark, locale } = usePreferences();
  const copy = getModelLabCopy(locale);
  const chart = getChartTheme(isDark);
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());

  const tensors = useMemo(() => data.tensors ?? [], [data.tensors]);

  const chartData = useMemo(
    () =>
      tensors.map((t) => ({
        name: t.name.length > 22 ? `…${t.name.slice(-20)}` : t.name,
        fullName: t.name,
        mean: t.mean !== null ? Number(t.mean.toFixed(6)) : 0,
        std: t.std !== null ? Number(t.std.toFixed(6)) : 0,
      })),
    [tensors],
  );

  const toggleTensor = (name: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  };

  const expandAll = () => setExpanded(new Set(tensors.map((t) => t.name)));
  const collapseAll = () => setExpanded(new Set());

  if (data.status === 'missing') {
    return <ErrorState message={data.error || copy.parameters.missingError} retryLabel={copy.retry} />;
  }

  if (data.status === 'corrupted') {
    return <ErrorState message={data.error || copy.parameters.corruptedError} retryLabel={copy.retry} />;
  }

  return (
    <div className="space-y-6">
      <PanelSurface>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="font-display text-lg font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
              {copy.parameters.heading}
            </h3>
            <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-[#695F53] dark:text-[#8FA59A]">
              <span className="font-mono">{data.checkpoint_name ?? copy.notProvided}</span>
              <span aria-hidden="true">·</span>
              <span>{data.cached ? copy.parameters.cacheHit : copy.parameters.freshCompute}</span>
              {data.tensor_source && (
                <>
                  <span aria-hidden="true">·</span>
                  <span>{data.tensor_source}</span>
                </>
              )}
            </div>
          </div>

          {isDqn && (
            <div
              role="tablist"
              aria-label="DQN Network Selection"
              className="inline-flex rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] p-1 dark:border-[#1E352B] dark:bg-[#09130F]"
            >
              <button
                type="button"
                role="tab"
                aria-selected={network === 'online'}
                onClick={() => onNetworkChange('online')}
                className={`min-h-[34px] rounded-md px-3 text-xs font-semibold transition-colors whitespace-nowrap ${
                  network === 'online'
                    ? 'bg-[#0B3D2E] text-[#FBF9F4] dark:bg-[#135A44] dark:text-[#EAD07A]'
                    : 'text-[#5F564B] hover:text-[#1A1714] dark:text-[#9CB0A6] dark:hover:text-[#FBF9F4]'
                }`}
              >
                {copy.parameters.networkOnline}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={network === 'target'}
                onClick={() => onNetworkChange('target')}
                className={`min-h-[34px] rounded-md px-3 text-xs font-semibold transition-colors whitespace-nowrap ${
                  network === 'target'
                    ? 'bg-[#0B3D2E] text-[#FBF9F4] dark:bg-[#135A44] dark:text-[#EAD07A]'
                    : 'text-[#5F564B] hover:text-[#1A1714] dark:text-[#9CB0A6] dark:hover:text-[#FBF9F4]'
                }`}
              >
                {copy.parameters.networkTarget}
              </button>
            </div>
          )}
        </div>

        <div className="mt-5 grid grid-cols-2 gap-4 border-t border-[#E8E1D3] pt-5 dark:border-[#1E352B] sm:grid-cols-4">
          <MetricCell
            label={copy.parameters.totalParams}
            value={(data.combined_total_parameters ?? data.total_parameters)?.toLocaleString() ?? copy.notProvided}
            sub={
              isDqn && data.combined_total_parameters && data.total_parameters
                ? `${locale === 'zh-TW' ? '當前網路' : 'Selected net'}: ${data.total_parameters.toLocaleString()}`
                : undefined
            }
          />
          <MetricCell
            label={copy.parameters.trainableParams}
            value={data.trainable_parameters?.toLocaleString() ?? copy.notProvided}
          />
          <MetricCell
            label={copy.parameters.nonTrainableParams}
            value={data.non_trainable_parameters?.toLocaleString() ?? copy.notProvided}
          />
          <MetricCell
            label={copy.parameters.ckptSize}
            value={formatBytes(data.file_size_bytes)}
            sub={`${data.tensor_count ?? tensors.length} tensors`}
          />
        </div>

        <div className="mt-5 grid grid-cols-2 gap-4 border-t border-[#E8E1D3] pt-5 dark:border-[#1E352B] sm:grid-cols-5">
          <MetricCell label={copy.parameters.weightMean} value={formatSigned(data.weight_mean, 6)} />
          <MetricCell label={copy.parameters.weightStd} value={formatNum(data.weight_std, 6)} />
          <MetricCell
            label={copy.parameters.weightMinMax}
            value={`${formatSigned(data.weight_min, 3)} / ${formatSigned(data.weight_max, 3)}`}
          />
          <MetricCell label={copy.parameters.zeroRatio} value={formatPct(data.zero_ratio, 2)} />
          <MetricCell
            label={copy.parameters.nonFinite}
            value={data.has_non_finite ? copy.parameters.detected : copy.parameters.noneDetected}
          />
        </div>

        <div className="mt-4 flex items-center gap-2 text-xs text-[#695F53] dark:text-[#8FA59A]">
          <Lock className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{copy.parameters.rawWeightsNote}</span>
        </div>
      </PanelSurface>

      {chartData.length > 0 && (
        <PanelSurface>
          <h4 className="mb-4 text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
            {copy.parameters.tensorStatsChart}
          </h4>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ bottom: 44 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                <XAxis
                  dataKey="name"
                  angle={-25}
                  textAnchor="end"
                  interval={0}
                  tick={{ fill: chart.tickFill, fontSize: 10 }}
                />
                <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} />
                <ReferenceLine y={0} stroke={chart.slate} strokeDasharray="3 3" />
                <Tooltip contentStyle={chart.tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="mean" name="Mean" fill={chart.gold} radius={[3, 3, 0, 0]} />
                <Bar dataKey="std" name="Std" fill={chart.pine} radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelSurface>
      )}

      <PanelSurface>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h4 className="text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
            {copy.parameters.tensorTableTitle}
          </h4>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={expandAll}
              className="min-h-[34px] rounded-md border border-[#DDD5C4] px-2.5 text-xs font-medium text-[#3A332B] transition-colors hover:bg-[#F3EFE6] dark:border-[#1E352B] dark:text-[#C7D3CC] dark:hover:bg-[#162B22]"
            >
              {copy.parameters.expandAll}
            </button>
            <button
              type="button"
              onClick={collapseAll}
              className="min-h-[34px] rounded-md border border-[#DDD5C4] px-2.5 text-xs font-medium text-[#3A332B] transition-colors hover:bg-[#F3EFE6] dark:border-[#1E352B] dark:text-[#C7D3CC] dark:hover:bg-[#162B22]"
            >
              {copy.parameters.collapseAll}
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[740px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#DDD5C4] text-[#5F564B] dark:border-[#1E352B] dark:text-[#9CB0A6]">
                <th className="py-2.5 pr-3 font-semibold">{copy.parameters.colTensor}</th>
                <th className="py-2.5 pr-3 font-semibold">{copy.parameters.colShape}</th>
                <th className="py-2.5 pr-3 font-semibold">{copy.parameters.colDtype}</th>
                <th className="py-2.5 pr-3 text-right font-semibold">{copy.parameters.colCount}</th>
                <th className="py-2.5 pr-3 text-right font-semibold">{copy.parameters.colMean}</th>
                <th className="py-2.5 pr-3 text-right font-semibold">{copy.parameters.colStd}</th>
                <th className="py-2.5 text-right font-semibold">{copy.parameters.colMinMax}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E8E1D3] dark:divide-[#1E352B]/70">
              {tensors.map((t) => {
                const isOpen = expanded.has(t.name);
                return (
                  <tr
                    key={t.name}
                    className="group cursor-pointer align-top transition-colors hover:bg-[#F3EFE6]/60 dark:hover:bg-[#13261F]/60"
                    onClick={() => toggleTensor(t.name)}
                  >
                    <td className="py-2.5 pr-3">
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        onClick={(e) => {
                          e.stopPropagation();
                          toggleTensor(t.name);
                        }}
                        className="flex items-center gap-1.5 text-left font-mono text-[#1A1714] dark:text-[#FBF9F4]"
                      >
                        {isOpen ? (
                          <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[#695F53]" aria-hidden="true" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#695F53]" aria-hidden="true" />
                        )}
                        <span>{t.name}</span>
                      </button>
                      {isOpen && (
                        <div className="mt-2 ml-5 grid grid-cols-2 gap-x-6 gap-y-1 text-[11px] text-[#5F564B] dark:text-[#9CB0A6] sm:grid-cols-4">
                          <span>L2 Norm: {formatNum(t.l2_norm, 4)}</span>
                          <span>Zero Ratio: {formatPct(t.zero_ratio, 2)}</span>
                          <span>
                            Trainable: {t.trainable ? copy.architecture.yes : copy.architecture.no}
                          </span>
                          <span>
                            NaN/Inf: {t.has_non_finite ? copy.parameters.detected : copy.parameters.noneDetected}
                          </span>
                        </div>
                      )}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-[#3A332B] dark:text-[#C7D3CC]">
                      {formatShape(t.shape)}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-[#5F564B] dark:text-[#9CB0A6]">
                      {t.dtype}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                      {t.num_parameters.toLocaleString()}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                      {formatSigned(t.mean, 6)}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                      {formatNum(t.std, 6)}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums">
                      {formatSigned(t.min, 4)} / {formatSigned(t.max, 4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </PanelSurface>
    </div>
  );
}

function TabularQWeightsView({ data }: { data: TabularQInspection }) {
  const { isDark, locale } = usePreferences();
  const copy = getModelLabCopy(locale);
  const chart = getChartTheme(isDark);

  const actionData = useMemo(
    () =>
      data.action_q_means
        ? Object.entries(data.action_q_means).map(([action, mean]) => ({
            action,
            mean: mean !== null ? Number(mean.toFixed(5)) : 0,
          }))
        : [],
    [data.action_q_means],
  );

  if (data.status === 'missing') {
    return <ErrorState message={data.error || copy.parameters.missingError} retryLabel={copy.retry} />;
  }

  if (data.status === 'corrupted') {
    return <ErrorState message={data.error || copy.parameters.corruptedError} retryLabel={copy.retry} />;
  }

  return (
    <div className="space-y-6">
      <PanelSurface>
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <h3 className="font-display text-lg font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
              {copy.parameters.heading}
            </h3>
            <p className="mt-1 text-xs font-medium text-[#967518] dark:text-[#EAD07A]">
              {copy.parameters.tabularSeparationBanner}
            </p>
          </div>
          <div className="font-mono text-xs text-[#695F53] dark:text-[#8FA59A]">
            {data.checkpoint_name ?? copy.notProvided} · {formatBytes(data.file_size_bytes)} ·{' '}
            {data.cached ? copy.parameters.cacheHit : copy.parameters.freshCompute}
          </div>
        </div>

        <div className="mt-5 grid grid-cols-2 gap-4 border-t border-[#E8E1D3] pt-5 dark:border-[#1E352B] sm:grid-cols-3 lg:grid-cols-6">
          <MetricCell
            label={copy.parameters.qEntries}
            value={data.q_table_entries?.toLocaleString() ?? copy.notProvided}
          />
          <MetricCell
            label={copy.parameters.qCells}
            value={data.q_value_cells?.toLocaleString() ?? copy.notProvided}
          />
          <MetricCell
            label={copy.parameters.nonZeroCells}
            value={data.non_zero_q_cells?.toLocaleString() ?? copy.notProvided}
            sub={`${locale === 'zh-TW' ? '零值比例' : 'Zero ratio'}: ${formatPct(data.zero_q_ratio, 1)}`}
          />
          <MetricCell label={copy.parameters.qMean} value={formatSigned(data.q_mean, 5)} />
          <MetricCell label={copy.parameters.qStd} value={formatNum(data.q_std, 5)} />
          <MetricCell
            label={copy.parameters.qMinMax}
            value={`${formatSigned(data.q_min, 3)} / ${formatSigned(data.q_max, 3)}`}
          />
        </div>

        <div className="mt-5 grid grid-cols-1 gap-6 border-t border-[#E8E1D3] pt-5 dark:border-[#1E352B] lg:grid-cols-2">
          <dl>
            <KeyValueRow
              label={copy.parameters.visitsTotal}
              value={data.total_visits?.toLocaleString() ?? copy.notProvided}
            />
            <KeyValueRow label={copy.parameters.visitsMean} value={formatNum(data.visits_mean, 2)} />
            <KeyValueRow label={copy.parameters.visitsMedian} value={formatNum(data.visits_median, 1)} />
            <KeyValueRow
              label={copy.parameters.visitsMax}
              value={data.visits_max?.toLocaleString() ?? copy.notProvided}
            />
          </dl>
          <dl>
            <KeyValueRow
              label={locale === 'zh-TW' ? '訪問 ≤ 3 次狀態' : 'States w/ ≤ 3 visits'}
              value={`${data.visits_le_3_count?.toLocaleString() ?? '—'} (${formatPct(data.visits_le_3_ratio, 1)})`}
            />
            <KeyValueRow
              label={locale === 'zh-TW' ? '訪問 ≥ 11 次狀態' : 'States w/ ≥ 11 visits'}
              value={`${data.visits_ge_11_count?.toLocaleString() ?? '—'} (${formatPct(data.visits_ge_11_ratio, 1)})`}
            />
            <KeyValueRow
              label={locale === 'zh-TW' ? 'Soft / Hard 狀態' : 'Soft / Hard states'}
              value={`${data.soft_states?.toLocaleString() ?? '—'} / ${data.hard_states?.toLocaleString() ?? '—'}`}
            />
            <KeyValueRow
              label={locale === 'zh-TW' ? '編碼模式' : 'Key mode'}
              value={data.key_mode ?? copy.notProvided}
            />
          </dl>
        </div>

        <div className="mt-4 flex items-center gap-2 text-xs text-[#695F53] dark:text-[#8FA59A]">
          <Lock className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{copy.parameters.rawWeightsNote}</span>
        </div>
      </PanelSurface>

      {actionData.length > 0 && (
        <PanelSurface>
          <h4 className="mb-4 text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
            {copy.parameters.actionQMeansTitle}
          </h4>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={actionData}>
                <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                <XAxis dataKey="action" tick={{ fill: chart.tickFill, fontSize: 12 }} />
                <YAxis tick={{ fill: chart.tickFill, fontSize: 12 }} />
                <ReferenceLine y={0} stroke={chart.slate} strokeDasharray="3 3" />
                <Tooltip contentStyle={chart.tooltipStyle} />
                <Bar dataKey="mean" name="Mean Q" fill={chart.gold} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelSurface>
      )}
    </div>
  );
}

export function ParametersWeightsPanel({
  data,
  loading,
  error,
  network,
  isDqn,
  onNetworkChange,
  onRetry,
}: ParametersWeightsPanelProps) {
  const { locale } = usePreferences();
  const copy = getModelLabCopy(locale);

  if (loading) {
    return <LoadingState message={copy.loading} />;
  }

  if (error) {
    return <ErrorState message={error} retryLabel={copy.retry} onRetry={onRetry} />;
  }

  if (!data) {
    return <EmptyState message={copy.selectModelHint} />;
  }

  if (data.parameter_kind === 'none') {
    return <EmptyState message={data.message || copy.parameters.notApplicable} />;
  }

  if (data.parameter_kind === 'tabular_q_table') {
    return <TabularQWeightsView data={data} />;
  }

  return (
    <NeuralWeightsView
      data={data}
      network={network}
      isDqn={isDqn}
      onNetworkChange={onNetworkChange}
    />
  );
}
