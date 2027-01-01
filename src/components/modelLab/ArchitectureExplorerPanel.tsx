import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { usePreferences } from '../../contexts/PreferencesContext';
import { getModelLabCopy } from '../../i18n/modelLabTranslations';
import type { ModelDetail } from '../../types/modelLab';
import { formatNum, formatShape } from '../../utils/modelLabFormat';
import { EmptyState, getChartTheme, KeyValueRow, MetricCell, PanelSurface } from './ModelLabShared';

interface ArchitectureExplorerPanelProps {
  detail: ModelDetail | null;
}

export function ArchitectureExplorerPanel({ detail }: ArchitectureExplorerPanelProps) {
  const { isDark, locale } = usePreferences();
  const copy = getModelLabCopy(locale);
  const chart = getChartTheme(isDark);

  if (!detail) {
    return <EmptyState message={copy.selectModelHint} />;
  }

  const arch = detail.architecture;

  if (arch.kind === 'algorithmic_reference') {
    return (
      <PanelSurface>
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="font-display text-lg font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
            {copy.architecture.refTitle}
          </h3>
          <span className="font-mono text-xs text-[#695F53] dark:text-[#8FA59A]">
            {detail.display_name} · {detail.model_version}
          </span>
        </div>
        <p className="mt-3 max-w-3xl text-sm leading-relaxed text-[#3A332B] dark:text-[#C7D3CC]">
          {arch.algorithm_summary}
        </p>

        <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div>
            <h4 className="mb-3 text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
              {copy.architecture.refSteps}
            </h4>
            <ol className="space-y-2.5 text-sm text-[#3A332B] dark:text-[#C7D3CC]">
              {arch.algorithm_steps.map((step, i) => (
                <li key={i} className="flex gap-3">
                  <span className="font-mono text-xs font-semibold tabular-nums text-[#967518] dark:text-[#EAD07A]">
                    {String(i + 1).padStart(2, '0')}.
                  </span>
                  <span className="leading-relaxed">{step}</span>
                </li>
              ))}
            </ol>
          </div>

          <div className="space-y-5">
            <div>
              <h4 className="mb-2 text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
                {copy.architecture.refComplexity}
              </h4>
              <p className="text-sm leading-relaxed text-[#3A332B] dark:text-[#C7D3CC]">
                {arch.complexity_notes}
              </p>
            </div>
            <div>
              <h4 className="mb-2 text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
                {copy.architecture.refLimitations}
              </h4>
              <ul className="space-y-1.5 text-sm text-[#3A332B] dark:text-[#C7D3CC]">
                {arch.known_limitations.map((lim, i) => (
                  <li key={i} className="flex gap-2">
                    <span aria-hidden="true">·</span>
                    <span>{lim}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </PanelSurface>
    );
  }

  if (arch.kind === 'tabular_q') {
    const evalBuckets = arch.eval_visit_buckets
      ? Object.entries(arch.eval_visit_buckets).map(([bucket, stats]) => ({
          bucket,
          n: stats.n,
          errorRatePct: Number((stats.error_rate * 100).toFixed(1)),
          meanRegret: Number(stats.mean_regret.toFixed(4)),
        }))
      : [];

    return (
      <div className="space-y-6">
        <PanelSurface>
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h3 className="font-display text-lg font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
              {copy.architecture.tabularTitle}
            </h3>
            <span className="font-mono text-xs text-[#695F53] dark:text-[#8FA59A]">
              {arch.class_name} · {arch.tabular_schema_version}
            </span>
          </div>

          <div className="mt-5 grid grid-cols-2 gap-4 border-t border-[#E8E1D3] pt-5 dark:border-[#1E352B] sm:grid-cols-4">
            <MetricCell
              label={copy.architecture.visitedStates}
              value={arch.num_states_visited?.toLocaleString() ?? copy.notProvided}
            />
            <MetricCell
              label={copy.architecture.qEntries}
              value={arch.q_table_entries?.toLocaleString() ?? copy.notProvided}
            />
            <MetricCell
              label={copy.architecture.encodingMode}
              value={arch.key_mode ?? copy.notProvided}
            />
            <MetricCell
              label={copy.architecture.unseenZeroVisits}
              value={arch.unseen_eval_unvisited_states?.toLocaleString() ?? copy.notProvided}
            />
          </div>

          <dl className="mt-5 grid grid-cols-1 gap-x-8 sm:grid-cols-2">
            <KeyValueRow
              label={copy.architecture.defaultStrategy}
              value={arch.default_action_strategy ?? copy.notProvided}
            />
            <KeyValueRow
              label={locale === 'zh-TW' ? '對子合法狀態數' : 'Pair-legal states'}
              value={arch.pair_legal_states?.toLocaleString() ?? copy.notProvided}
            />
            <KeyValueRow
              label={locale === 'zh-TW' ? '加倍合法狀態數' : 'Double-legal states'}
              value={arch.double_legal_states?.toLocaleString() ?? copy.notProvided}
            />
            <KeyValueRow
              label={locale === 'zh-TW' ? '分牌後子手牌狀態數' : 'Split subhand states'}
              value={arch.split_subhand_states?.toLocaleString() ?? copy.notProvided}
            />
          </dl>

          <p className="mt-4 text-xs leading-relaxed text-[#695F53] dark:text-[#8FA59A]">
            {copy.architecture.unvisitedNote}: {arch.unvisited_state_count_note}
          </p>
        </PanelSurface>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <PanelSurface>
            <h4 className="mb-4 text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
              {copy.architecture.visitDistChart}
            </h4>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={arch.visitation_distribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                  <XAxis dataKey="bucket" tick={{ fill: chart.tickFill, fontSize: 12 }} />
                  <YAxis tick={{ fill: chart.tickFill, fontSize: 12 }} />
                  <Tooltip contentStyle={chart.tooltipStyle} />
                  <Bar
                    dataKey="count"
                    name={locale === 'zh-TW' ? '狀態數' : 'States'}
                    fill={chart.pine}
                    radius={[4, 4, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </PanelSurface>

          <PanelSurface>
            <h4 className="mb-4 text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
              {copy.architecture.evalVisitBucketsTitle}
            </h4>
            {evalBuckets.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#DDD5C4] text-[#5F564B] dark:border-[#1E352B] dark:text-[#9CB0A6]">
                      <th className="py-2 pr-3 font-semibold">Bucket</th>
                      <th className="py-2 pr-3 text-right font-semibold">n</th>
                      <th className="py-2 pr-3 text-right font-semibold">Error Rate</th>
                      <th className="py-2 text-right font-semibold">Mean Regret</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E8E1D3] dark:divide-[#1E352B]/70">
                    {evalBuckets.map((row) => (
                      <tr key={row.bucket}>
                        <td className="py-2.5 pr-3 font-mono text-[#1A1714] dark:text-[#F3EFE6]">
                          {row.bucket}
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono tabular-nums">{row.n}</td>
                        <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                          {row.errorRatePct.toFixed(1)}%
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums">
                          {formatNum(row.meanRegret, 4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <EmptyState message={copy.notProvided} />
            )}
          </PanelSurface>
        </div>

        {arch.tabular_limitations.length > 0 && (
          <PanelSurface>
            <h4 className="mb-3 text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
              {copy.architecture.limitationsTitle}
            </h4>
            <ul className="space-y-1.5 text-xs leading-relaxed text-[#3A332B] dark:text-[#C7D3CC]">
              {arch.tabular_limitations.map((lim, i) => (
                <li key={i} className="flex gap-2">
                  <span aria-hidden="true">·</span>
                  <span>{lim}</span>
                </li>
              ))}
            </ul>
          </PanelSurface>
        )}
      </div>
    );
  }

  // Supervised MLP or DQN
  const isDqn = arch.kind === 'dqn';

  return (
    <div className="space-y-6">
      <PanelSurface>
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="font-display text-lg font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
            {copy.architecture.heading}
          </h3>
          <span className="font-mono text-xs text-[#695F53] dark:text-[#8FA59A]">
            {arch.class_name} · {arch.feature_schema_version}
          </span>
        </div>

        <div className="mt-5 grid grid-cols-2 gap-4 border-t border-[#E8E1D3] pt-5 dark:border-[#1E352B] sm:grid-cols-3 lg:grid-cols-6">
          <MetricCell label={copy.architecture.inputDim} value={arch.input_dim} />
          <MetricCell
            label={copy.architecture.hiddenDims}
            value={`[${arch.hidden_dims.join(', ')}]`}
          />
          <MetricCell label={copy.architecture.outputDim} value={arch.output_dim} />
          <MetricCell
            label={copy.architecture.totalParams}
            value={arch.total_parameters.toLocaleString()}
          />
          <MetricCell
            label={copy.architecture.trainableParams}
            value={arch.trainable_parameters.toLocaleString()}
          />
          <MetricCell
            label={copy.architecture.nonTrainableParams}
            value={arch.non_trainable_parameters.toLocaleString()}
          />
        </div>

        <dl className="mt-5 grid grid-cols-1 gap-x-8 sm:grid-cols-2">
          <KeyValueRow label={copy.architecture.featureSchema} value={arch.feature_schema_version} />
          <KeyValueRow label={copy.architecture.actionMasking} value={arch.action_masking} mono={false} />
          {arch.kind === 'supervised_mlp' && (
            <>
              <KeyValueRow label={copy.architecture.taskMode} value={arch.task_mode} />
              <KeyValueRow label={copy.architecture.dropout} value={String(arch.dropout)} />
            </>
          )}
          <KeyValueRow
            label={locale === 'zh-TW' ? '輸出動作順序' : 'Action Order'}
            value={arch.action_order.join(' / ')}
          />
        </dl>

        {/* Compact visual flow diagram */}
        <div className="mt-6 flex flex-wrap items-center gap-2 overflow-x-auto border-t border-[#E8E1D3] pt-5 dark:border-[#1E352B]">
          <div className="rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-3 py-2 text-xs dark:border-[#1E352B] dark:bg-[#101F19] shrink-0">
            <div className="font-semibold text-[#1A1714] dark:text-[#FBF9F4]">Input</div>
            <div className="font-mono text-[11px] text-[#695F53] dark:text-[#8FA59A]">
              dim={arch.input_dim}
            </div>
          </div>
          {arch.hidden_dims.map((h, i) => (
            <div key={i} className="flex items-center gap-2 shrink-0">
              <span className="text-xs text-[#695F53] dark:text-[#8FA59A]" aria-hidden="true">
                →
              </span>
              <div className="rounded-lg border border-[#0B3D2E]/30 bg-[#0B3D2E]/6 px-3 py-2 text-xs dark:border-[#2D9E7A]/40 dark:bg-[#135A44]/20">
                <div className="font-semibold text-[#0B3D2E] dark:text-[#EAD07A]">
                  Hidden {i + 1}
                </div>
                <div className="font-mono text-[11px] text-[#3A332B] dark:text-[#C7D3CC]">
                  Linear({h}) + LN + ReLU
                </div>
              </div>
            </div>
          ))}
          <span className="text-xs text-[#695F53] dark:text-[#8FA59A]" aria-hidden="true">
            →
          </span>
          <div className="rounded-lg border border-[#D4AF37]/50 bg-[#D4AF37]/10 px-3 py-2 text-xs shrink-0">
            <div className="font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
              {isDqn ? 'Q-Head' : 'Dual Heads'}
            </div>
            <div className="font-mono text-[11px] text-[#5F564B] dark:text-[#C7D3CC]">
              {isDqn ? `Q(s,a) · ${arch.output_dim}` : `EV(${arch.output_dim}) + Policy(${arch.output_dim})`}
            </div>
          </div>
        </div>
      </PanelSurface>

      {isDqn && (
        <PanelSurface>
          <h4 className="mb-3 font-display text-base font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
            {copy.architecture.dqnTitle}
          </h4>
          <dl className="grid grid-cols-1 gap-x-8 sm:grid-cols-2">
            <KeyValueRow
              label={copy.architecture.doubleDqn}
              value={arch.use_double_dqn ? copy.architecture.enabled : copy.architecture.disabled}
              mono={false}
            />
            <KeyValueRow
              label={copy.architecture.targetNetwork}
              value={`${arch.target_network.parameter_count.toLocaleString()} params (${arch.target_network.trainable ? 'trainable' : 'frozen'})`}
            />
            <KeyValueRow label={copy.architecture.updateMode} value={arch.target_network.update_mode} />
            <KeyValueRow
              label={copy.architecture.targetFreq}
              value={`${arch.target_network.target_update_freq} (τ=${arch.target_network.tau})`}
            />
            <KeyValueRow
              label={copy.architecture.targetSyncs}
              value={arch.target_network.target_sync_count?.toLocaleString() ?? copy.notProvided}
            />
            <KeyValueRow
              label={copy.architecture.replayBuffer}
              value={arch.replay_buffer.capacity.toLocaleString()}
            />
            <KeyValueRow
              label={copy.architecture.replayFinalSize}
              value={arch.replay_buffer.final_size?.toLocaleString() ?? copy.notProvided}
            />
            <KeyValueRow
              label={copy.architecture.exploration}
              value={`ε: ${arch.exploration.eps_start} → ${arch.exploration.eps_end} / ${arch.exploration.eps_decay_steps.toLocaleString()} steps`}
            />
          </dl>

          {arch.initialized_from && (
            <div className="mt-4 border-t border-[#E8E1D3] pt-4 dark:border-[#1E352B]">
              <div className="mb-1.5 text-xs font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
                {copy.architecture.warmStartTitle}
              </div>
              <div className="font-mono text-xs text-[#5F564B] dark:text-[#9CB0A6]">
                {String(arch.initialized_from.supervised_model_version ?? copy.notProvided)} · seed{' '}
                {String(arch.initialized_from.supervised_seed ?? copy.notProvided)} · head{' '}
                {String(arch.initialized_from.head_source ?? copy.notProvided)} · copied{' '}
                {String(arch.initialized_from.copied_tensors ?? '—')} tensors
              </div>
            </div>
          )}
        </PanelSurface>
      )}

      <PanelSurface>
        <h4 className="mb-3 text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
          {copy.architecture.layerTableTitle}
        </h4>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[700px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#DDD5C4] text-[#5F564B] dark:border-[#1E352B] dark:text-[#9CB0A6]">
                <th className="py-2.5 pr-4 font-semibold">{copy.architecture.colLayer}</th>
                <th className="py-2.5 pr-4 font-semibold">{copy.architecture.colType}</th>
                <th className="py-2.5 pr-4 text-right font-semibold">{copy.architecture.colDims}</th>
                <th className="py-2.5 pr-4 font-semibold">{copy.architecture.colActivation}</th>
                <th className="py-2.5 pr-4 font-semibold">{copy.architecture.colShapes}</th>
                <th className="py-2.5 pr-4 text-right font-semibold">{copy.architecture.colParams}</th>
                <th className="py-2.5 text-right font-semibold">{copy.architecture.colTrainable}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E8E1D3] dark:divide-[#1E352B]/70">
              {arch.layers.map((layer, idx) => (
                <tr key={idx}>
                  <td className="py-2.5 pr-4 font-mono text-[#1A1714] dark:text-[#FBF9F4]">
                    {layer.name}
                  </td>
                  <td className="py-2.5 pr-4 text-[#3A332B] dark:text-[#C7D3CC]">
                    {layer.layer_type}
                  </td>
                  <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-[#3A332B] dark:text-[#C7D3CC]">
                    {layer.input_dim} → {layer.output_dim}
                  </td>
                  <td className="py-2.5 pr-4 text-[#3A332B] dark:text-[#C7D3CC]">
                    {layer.activation ?? '—'}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-[11px] text-[#5F564B] dark:text-[#9CB0A6]">
                    {layer.weight_shape ? `W${formatShape(layer.weight_shape)}` : '—'}
                    {layer.bias_shape ? ` · b${formatShape(layer.bias_shape)}` : ''}
                  </td>
                  <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-[#1A1714] dark:text-[#FBF9F4]">
                    {layer.parameters.toLocaleString()}
                  </td>
                  <td className="py-2.5 text-right text-[#3A332B] dark:text-[#C7D3CC]">
                    {layer.trainable ? copy.architecture.yes : copy.architecture.no}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {isDqn && (
          <p className="mt-3 text-xs text-[#695F53] dark:text-[#8FA59A]">
            {locale === 'zh-TW'
              ? `以上為 Online Q-Network (${arch.online_parameters.toLocaleString()} params)；Target Network 結構相同且凍結 (${arch.non_trainable_parameters.toLocaleString()} non-trainable params)。`
              : `Online Q-Network shown above (${arch.online_parameters.toLocaleString()} params); Target Network mirrors the exact topology and is frozen (${arch.non_trainable_parameters.toLocaleString()} non-trainable params).`}
          </p>
        )}
      </PanelSurface>
    </div>
  );
}
