import { useState } from 'react';
import { ChevronLeft, ChevronRight, Eye, Lock, X } from 'lucide-react';
import { fetchCheckpointInspection } from '../../api/modelLab';
import { usePreferences } from '../../contexts/PreferencesContext';
import { getModelLabCopy } from '../../i18n/modelLabTranslations';
import type {
  CheckpointDetailResponse,
  CheckpointSummary,
  NamedOption,
} from '../../types/modelLab';
import {
  computeTotalPages,
  formatBytes,
  formatNum,
  formatPct,
  formatSigned,
  formatTimestamp,
} from '../../utils/modelLabFormat';
import {
  EmptyState,
  ErrorState,
  KeyValueRow,
  LoadingState,
  MetricCell,
  PanelSurface,
} from './ModelLabShared';

interface CheckpointManagerPanelProps {
  items: CheckpointSummary[];
  total: number;
  page: number;
  pageSize: number;
  loading: boolean;
  error: string | null;
  families: NamedOption[];
  familyFilter: string;
  roleFilter: string;
  onFamilyChange: (value: string) => void;
  onRoleChange: (value: string) => void;
  onPageChange: (page: number) => void;
  onRetry: () => void;
}

export function CheckpointManagerPanel({
  items,
  total,
  page,
  pageSize,
  loading,
  error,
  families,
  familyFilter,
  roleFilter,
  onFamilyChange,
  onRoleChange,
  onPageChange,
  onRetry,
}: CheckpointManagerPanelProps) {
  const { locale } = usePreferences();
  const copy = getModelLabCopy(locale);
  const totalPages = computeTotalPages(total, pageSize);

  const [inspectId, setInspectId] = useState<string | null>(null);
  const [inspectData, setInspectData] = useState<CheckpointDetailResponse | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [inspectError, setInspectError] = useState<string | null>(null);

  const handleInspect = async (checkpointId: string) => {
    setInspectId(checkpointId);
    setInspectLoading(true);
    setInspectError(null);
    try {
      const result = await fetchCheckpointInspection(checkpointId);
      setInspectData(result);
    } catch (err) {
      setInspectData(null);
      setInspectError(err instanceof Error ? err.message : copy.parameters.corruptedError);
    } finally {
      setInspectLoading(false);
    }
  };

  const closeInspector = () => {
    setInspectId(null);
    setInspectData(null);
    setInspectError(null);
  };

  return (
    <div className="space-y-6">
      <PanelSurface>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-display text-lg font-semibold text-mc-ink dark:text-mc-ivory">
              {copy.checkpoints.heading}
            </h3>
            <p className="mt-0.5 flex items-center gap-1.5 text-xs text-[#695F53] dark:text-[#8FA59A]">
              <Lock className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>{copy.readOnlyNote}</span>
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label={copy.explorer.familyFilter}
              value={familyFilter}
              onChange={(e) => onFamilyChange(e.target.value)}
              className="min-h-[40px] rounded-lg border border-mc-border bg-mc-canvas px-3 text-xs text-mc-ink focus:outline-none focus:ring-2 focus:ring-mc-gold dark:border-mc-border-dark dark:bg-mc-obsidian dark:text-mc-canvas"
            >
              <option value="">{copy.explorer.allFamilies}</option>
              {families
                .filter((f) => ['supervised_nn', 'deep_rl', 'tabular_rl'].includes(f.id))
                .map((f) => (
                  <option key={f.id} value={f.id}>
                    {f.label}
                  </option>
                ))}
            </select>

            <select
              aria-label={copy.checkpoints.roleFilter}
              value={roleFilter}
              onChange={(e) => onRoleChange(e.target.value)}
              className="min-h-[40px] rounded-lg border border-mc-border bg-mc-canvas px-3 text-xs text-mc-ink focus:outline-none focus:ring-2 focus:ring-mc-gold dark:border-mc-border-dark dark:bg-mc-obsidian dark:text-mc-canvas"
            >
              <option value="">{copy.checkpoints.allRoles}</option>
              <option value="best">{copy.checkpoints.roleLabels.best}</option>
              <option value="latest">{copy.checkpoints.roleLabels.latest}</option>
              <option value="experiment">{copy.checkpoints.roleLabels.experiment}</option>
            </select>
          </div>
        </div>

        <div className="mt-4">
          {loading ? (
            <LoadingState message={copy.loading} />
          ) : error ? (
            <ErrorState message={error} retryLabel={copy.retry} onRetry={onRetry} />
          ) : items.length === 0 ? (
            <EmptyState message={copy.empty} />
          ) : (
            <>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[820px] border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-mc-border text-[#5F564B] dark:border-mc-border-dark dark:text-[#9CB0A6]">
                      <th className="py-2.5 pr-4 font-semibold">{copy.checkpoints.colName}</th>
                      <th className="py-2.5 pr-4 font-semibold">{copy.checkpoints.colFamily}</th>
                      <th className="py-2.5 pr-3 text-right font-semibold">{copy.checkpoints.colSeed}</th>
                      <th className="py-2.5 pr-3 font-semibold">{copy.checkpoints.colRole}</th>
                      <th className="py-2.5 pr-3 text-right font-semibold">{copy.checkpoints.colSize}</th>
                      <th className="py-2.5 pr-3 font-semibold">{copy.checkpoints.colDataset}</th>
                      <th className="py-2.5 pr-3 font-semibold">{copy.checkpoints.colStatus}</th>
                      <th className="py-2.5 pr-3 font-semibold">{copy.checkpoints.colCreated}</th>
                      <th className="py-2.5 text-right font-semibold">{copy.checkpoints.colAction}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-mc-linen dark:divide-mc-border-dark/70">
                    {items.map((ckpt) => (
                      <tr
                        key={ckpt.checkpoint_id}
                        className={`transition-colors hover:bg-mc-canvas/60 dark:hover:bg-[#13261F]/60 ${
                          inspectId === ckpt.checkpoint_id ? 'bg-mc-gold/8 dark:bg-mc-pine-light/25' : ''
                        }`}
                      >
                        <td className="py-2.5 pr-4">
                          <div className="font-medium text-mc-ink dark:text-mc-ivory">
                            {ckpt.artifact_label}
                          </div>
                          <div className="font-mono text-[11px] text-[#695F53] dark:text-[#8FA59A]">
                            {ckpt.name}
                          </div>
                        </td>
                        <td className="py-2.5 pr-4">
                          <div className="text-[#3A332B] dark:text-[#C7D3CC]">{ckpt.family_label}</div>
                          <div className="font-mono text-[11px] text-[#695F53] dark:text-[#8FA59A]">
                            {ckpt.model_version}
                          </div>
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                          {ckpt.seed ?? '—'}
                        </td>
                        <td className="py-2.5 pr-3 font-medium text-mc-ink dark:text-mc-gold-bright">
                          {copy.checkpoints.roleLabels[ckpt.role]}
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                          {formatBytes(ckpt.file_size_bytes)}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-[11px] text-[#5F564B] dark:text-[#9CB0A6]">
                          {ckpt.dataset_id ?? copy.notProvided}
                        </td>
                        <td className="py-2.5 pr-3">
                          <span
                            className={
                              ckpt.status === 'available'
                                ? 'font-medium text-mc-pine dark:text-[#6EE7B7]'
                                : 'font-medium text-mc-crimson dark:text-[#FDA4AF]'
                            }
                          >
                            {ckpt.status === 'available'
                              ? copy.checkpoints.statusAvailable
                              : copy.checkpoints.statusMissing}
                          </span>
                          <div className="text-[11px] text-[#695F53] dark:text-[#8FA59A]">
                            {ckpt.registered_in_registry
                              ? copy.checkpoints.registered
                              : copy.checkpoints.companion}
                          </div>
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-[11px] tabular-nums text-[#5F564B] dark:text-[#9CB0A6]">
                          {formatTimestamp(ckpt.created_at_utc, copy.notProvided)}
                        </td>
                        <td className="py-2.5 text-right">
                          <button
                            type="button"
                            onClick={() => handleInspect(ckpt.checkpoint_id)}
                            className="inline-flex min-h-[40px] items-center gap-1 rounded-lg border border-mc-border px-2.5 text-xs font-semibold text-mc-ink transition-colors hover:bg-mc-canvas dark:border-mc-border-dark dark:text-mc-canvas dark:hover:bg-[#162B22] whitespace-nowrap"
                          >
                            <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>{copy.checkpoints.inspectBtn}</span>
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-mc-linen pt-3 text-xs dark:border-mc-border-dark">
                <span className="text-[#5F564B] dark:text-[#9CB0A6]">
                  {copy.explorer.pageInfo(page, totalPages, total)}
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={page <= 1}
                    onClick={() => onPageChange(page - 1)}
                    className="inline-flex min-h-[40px] items-center gap-1 rounded-lg border border-mc-border px-2.5 font-medium text-mc-ink disabled:opacity-40 dark:border-mc-border-dark dark:text-mc-canvas"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{copy.explorer.prev}</span>
                  </button>
                  <button
                    type="button"
                    disabled={page >= totalPages}
                    onClick={() => onPageChange(page + 1)}
                    className="inline-flex min-h-[40px] items-center gap-1 rounded-lg border border-mc-border px-2.5 font-medium text-mc-ink disabled:opacity-40 dark:border-mc-border-dark dark:text-mc-canvas"
                  >
                    <span>{copy.explorer.next}</span>
                    <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      </PanelSurface>

      {inspectId && (
        <PanelSurface>
          <div className="mb-4 flex items-start justify-between gap-3">
            <div>
              <h4 className="font-display text-base font-semibold text-mc-ink dark:text-mc-ivory">
                {copy.checkpoints.inspectorTitle}
              </h4>
              {inspectData && (
                <p className="mt-0.5 font-mono text-xs text-[#695F53] dark:text-[#8FA59A]">
                  {inspectData.name} · {inspectData.model_version} · seed {inspectData.seed ?? '—'}
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={closeInspector}
              aria-label={copy.checkpoints.closeInspector}
              className="inline-flex min-h-[40px] items-center gap-1 rounded-lg border border-mc-border px-2.5 text-xs font-medium text-[#3A332B] hover:bg-mc-canvas dark:border-mc-border-dark dark:text-[#C7D3CC] dark:hover:bg-[#162B22]"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{copy.checkpoints.closeInspector}</span>
            </button>
          </div>

          {inspectLoading ? (
            <LoadingState message={copy.loading} />
          ) : inspectError ? (
            <ErrorState message={inspectError} retryLabel={copy.retry} onRetry={() => handleInspect(inspectId)} />
          ) : inspectData ? (
            <div className="space-y-4">
              {inspectData.inspection.parameter_kind === 'neural_weights' &&
              inspectData.inspection.status === 'ok' ? (
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
                  <MetricCell
                    label={copy.parameters.totalParams}
                    value={inspectData.inspection.total_parameters?.toLocaleString() ?? '—'}
                  />
                  <MetricCell
                    label={copy.parameters.weightMean}
                    value={formatSigned(inspectData.inspection.weight_mean, 6)}
                  />
                  <MetricCell
                    label={copy.parameters.weightStd}
                    value={formatNum(inspectData.inspection.weight_std, 6)}
                  />
                  <MetricCell
                    label={copy.parameters.zeroRatio}
                    value={formatPct(inspectData.inspection.zero_ratio, 2)}
                  />
                  <MetricCell
                    label={copy.parameters.ckptSize}
                    value={formatBytes(inspectData.file_size_bytes)}
                  />
                </div>
              ) : inspectData.inspection.parameter_kind === 'tabular_q_table' &&
                inspectData.inspection.status === 'ok' ? (
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
                  <MetricCell
                    label={copy.parameters.qEntries}
                    value={inspectData.inspection.q_table_entries?.toLocaleString() ?? '—'}
                  />
                  <MetricCell
                    label={copy.parameters.qMean}
                    value={formatSigned(inspectData.inspection.q_mean, 5)}
                  />
                  <MetricCell
                    label={copy.parameters.qStd}
                    value={formatNum(inspectData.inspection.q_std, 5)}
                  />
                  <MetricCell
                    label={copy.parameters.visitsTotal}
                    value={inspectData.inspection.total_visits?.toLocaleString() ?? '—'}
                  />
                  <MetricCell
                    label={copy.parameters.ckptSize}
                    value={formatBytes(inspectData.file_size_bytes)}
                  />
                </div>
              ) : (
                <ErrorState
                  message={inspectData.inspection.error || copy.parameters.corruptedError}
                  retryLabel={copy.retry}
                />
              )}

              <dl className="grid grid-cols-1 gap-x-8 border-t border-mc-linen pt-3 dark:border-mc-border-dark sm:grid-cols-2">
                <KeyValueRow label={copy.checkpoints.sourceGroup} value={inspectData.source_group} />
                <KeyValueRow
                  label={copy.checkpoints.colDataset}
                  value={inspectData.dataset_id ?? copy.notProvided}
                />
                <KeyValueRow
                  label={copy.training.status}
                  value={inspectData.training_status ?? copy.notProvided}
                  mono={false}
                />
                <KeyValueRow
                  label={copy.checkpoints.colCreated}
                  value={formatTimestamp(inspectData.created_at_utc, copy.notProvided)}
                />
              </dl>
            </div>
          ) : null}
        </PanelSurface>
      )}
    </div>
  );
}
