import { useMemo } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { usePreferences } from '../../contexts/PreferencesContext';
import { getModelLabCopy } from '../../i18n/modelLabTranslations';
import type { ModelDetail } from '../../types/modelLab';
import {
  formatDuration,
  formatNum,
  formatValueOrMissing,
} from '../../utils/modelLabFormat';
import {
  EmptyState,
  getChartTheme,
  KeyValueRow,
  PanelSurface,
} from './ModelLabShared';

interface TrainingConfigPanelProps {
  detail: ModelDetail | null;
}

export function TrainingConfigPanel({ detail }: TrainingConfigPanelProps) {
  const { isDark, locale } = usePreferences();
  const copy = getModelLabCopy(locale);
  const chart = getChartTheme(isDark);
  const missing = copy.notProvided;

  const curveMeta = useMemo<{
    kind: 'supervised' | 'rl';
    xKey: string;
    rows: Array<Record<string, number | null>>;
  } | null>(() => {
    const curve = detail?.training_curve ?? [];
    if (curve.length === 0) return null;
    const sample = curve[0];
    if ('epoch' in sample) {
      return {
        kind: 'supervised',
        xKey: 'epoch',
        rows: curve.map((r) => ({
          epoch: Number(r.epoch ?? 0),
          train_loss: typeof r.train_loss === 'number' ? Number(r.train_loss.toFixed(5)) : null,
          val_loss: typeof r.val_loss === 'number' ? Number(r.val_loss.toFixed(5)) : null,
          val_mean_ev_regret:
            typeof r.val_mean_ev_regret === 'number' ? Number(r.val_mean_ev_regret.toFixed(5)) : null,
          val_oracle_agreement_rate:
            typeof r.val_oracle_agreement_rate === 'number'
              ? Number((r.val_oracle_agreement_rate * 100).toFixed(2))
              : null,
        })),
      };
    }
    const xKey = 'episode' in sample ? 'episode' : 'step' in sample ? 'step' : 'index';
    return {
      kind: 'rl',
      xKey,
      rows: curve.map((r, idx) => ({
        [xKey]: Number(r[xKey] ?? idx + 1),
        avg_reward_units:
          typeof r.avg_reward_units === 'number'
            ? Number(r.avg_reward_units.toFixed(4))
            : typeof r.ev_percent === 'number'
              ? Number((r.ev_percent / 100).toFixed(4))
              : null,
        mean_loss: typeof r.mean_loss === 'number' ? Number(r.mean_loss.toFixed(5)) : null,
      })),
    };
  }, [detail?.training_curve]);

  if (!detail) {
    return <EmptyState message={copy.selectModelHint} />;
  }

  const cfg = detail.training_config;
  if (!cfg) {
    return <EmptyState message={copy.training.noConfig} />;
  }

  const epochsDisplay =
    cfg.epochs_completed !== undefined && cfg.epochs_completed !== null
      ? `${cfg.epochs_completed} / ${cfg.epochs ?? missing}`
      : cfg.epochs !== null && cfg.epochs !== undefined
        ? String(cfg.epochs)
        : missing;

  const explorationText = cfg.exploration
    ? [
        cfg.exploration.eps_start !== undefined && cfg.exploration.eps_start !== null
          ? `ε ${cfg.exploration.eps_start} → ${cfg.exploration.eps_end ?? '—'}`
          : null,
        cfg.exploration.eps_decay_steps
          ? `${cfg.exploration.eps_decay_steps.toLocaleString()} steps`
          : null,
        cfg.exploration.eps_decay_episodes
          ? `${cfg.exploration.eps_decay_episodes.toLocaleString()} eps`
          : null,
        cfg.exploration.final_epsilon !== undefined && cfg.exploration.final_epsilon !== null
          ? `final ${Number(cfg.exploration.final_epsilon).toFixed(4)}`
          : null,
      ]
        .filter(Boolean)
        .join(' · ') || missing
    : missing;

  const replayText = cfg.replay_buffer
    ? [
        cfg.replay_buffer.capacity
          ? `cap ${cfg.replay_buffer.capacity.toLocaleString()}`
          : null,
        cfg.replay_buffer.min_replay_size
          ? `min ${cfg.replay_buffer.min_replay_size.toLocaleString()}`
          : null,
        cfg.replay_buffer.replay_saved !== undefined && cfg.replay_buffer.replay_saved !== null
          ? `saved: ${cfg.replay_buffer.replay_saved ? 'Yes' : 'No'}`
          : null,
      ]
        .filter(Boolean)
        .join(' · ') || missing
    : missing;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <PanelSurface>
          <h3 className="mb-3 font-display text-base font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
            {copy.training.datasetSection}
          </h3>
          <dl>
            <KeyValueRow label={copy.training.datasetId} value={formatValueOrMissing(cfg.dataset_id, missing)} />
            <KeyValueRow
              label={copy.training.datasetVersion}
              value={formatValueOrMissing(cfg.dataset_version, missing)}
            />
            <KeyValueRow label={copy.training.seed} value={formatValueOrMissing(cfg.seed, missing)} />
            <KeyValueRow
              label={copy.training.duration}
              value={formatDuration(cfg.training_duration_sec, missing)}
            />
            <KeyValueRow
              label={copy.training.status}
              value={formatValueOrMissing(cfg.status, missing)}
              mono={false}
            />
            <KeyValueRow
              label={copy.training.leakageCheck}
              value={
                cfg.test_split_accessed_during_training === undefined ||
                cfg.test_split_accessed_during_training === null
                  ? cfg.test_seed_accessed_during_training === undefined ||
                    cfg.test_seed_accessed_during_training === null
                    ? missing
                    : cfg.test_seed_accessed_during_training
                      ? copy.architecture.yes
                      : copy.architecture.no
                  : cfg.test_split_accessed_during_training
                    ? copy.architecture.yes
                    : copy.architecture.no
              }
              mono={false}
            />
          </dl>
        </PanelSurface>

        <PanelSurface>
          <h3 className="mb-3 font-display text-base font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
            {copy.training.datasetDetailsTitle}
          </h3>
          {detail.dataset ? (
            <dl>
              <KeyValueRow label="ID" value={detail.dataset.dataset_id} />
              <KeyValueRow
                label={copy.training.samples}
                value={detail.dataset.num_samples?.toLocaleString() ?? missing}
              />
              <KeyValueRow
                label="Seed / Split Seed"
                value={`${detail.dataset.seed ?? missing} / ${detail.dataset.split_seed ?? missing}`}
              />
              <KeyValueRow
                label={copy.training.oracleModel}
                value={`${detail.dataset.oracle_model ?? missing} (${detail.dataset.oracle_mode ?? missing})`}
              />
              <KeyValueRow
                label={copy.training.leakageVerified}
                value={detail.dataset.leakage_verified ? copy.training.verified : missing}
                mono={false}
              />
              <KeyValueRow
                label="Splits"
                value={
                  detail.dataset.split_counts
                    ? Object.entries(detail.dataset.split_counts)
                        .map(([k, v]) => `${k}: ${v.toLocaleString()}`)
                        .join(' · ')
                    : missing
                }
              />
            </dl>
          ) : (
            <EmptyState message={missing} />
          )}
        </PanelSurface>
      </div>

      <PanelSurface>
        <h3 className="mb-3 font-display text-base font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
          {copy.training.hyperparamsSection}
        </h3>
        <dl className="grid grid-cols-1 gap-x-8 sm:grid-cols-2">
          <KeyValueRow label={copy.training.epochs} value={epochsDisplay} />
          <KeyValueRow label={copy.training.bestEpoch} value={formatValueOrMissing(cfg.best_epoch, missing)} />
          <KeyValueRow
            label={copy.training.episodes}
            value={cfg.episodes !== null && cfg.episodes !== undefined ? cfg.episodes.toLocaleString() : missing}
          />
          <KeyValueRow
            label={copy.training.envSteps}
            value={cfg.env_steps ? cfg.env_steps.toLocaleString() : missing}
          />
          <KeyValueRow
            label={copy.training.gradSteps}
            value={cfg.grad_steps ? cfg.grad_steps.toLocaleString() : missing}
          />
          <KeyValueRow
            label={copy.training.totalUpdates}
            value={cfg.total_updates ? cfg.total_updates.toLocaleString() : missing}
          />
          <KeyValueRow label={copy.training.lr} value={formatValueOrMissing(cfg.learning_rate, missing)} />
          <KeyValueRow label={copy.training.batchSize} value={formatValueOrMissing(cfg.batch_size, missing)} />
          <KeyValueRow label={copy.training.optimizer} value={formatValueOrMissing(cfg.optimizer, missing)} />
          <KeyValueRow label={copy.training.lossFn} value={formatValueOrMissing(cfg.loss_function, missing)} />
          <KeyValueRow label={copy.training.gamma} value={formatValueOrMissing(cfg.discount_factor, missing)} />
          <KeyValueRow label={copy.training.weightDecay} value={formatValueOrMissing(cfg.weight_decay, missing)} />
          <KeyValueRow label={copy.training.maxGradNorm} value={formatValueOrMissing(cfg.max_grad_norm, missing)} />
          <KeyValueRow
            label={copy.training.policyLossWeight}
            value={formatValueOrMissing(cfg.policy_loss_weight, missing)}
          />
          <KeyValueRow
            label={copy.training.seWeightScale}
            value={formatValueOrMissing(cfg.se_weight_scale, missing)}
          />
          <KeyValueRow
            label={copy.training.earlyStopping}
            value={formatValueOrMissing(cfg.early_stopping_patience, missing)}
          />
          <KeyValueRow
            label={copy.training.regretWeightAlpha}
            value={formatValueOrMissing(cfg.regret_weight_alpha, missing)}
          />
          <KeyValueRow
            label={copy.training.softRegretWeight}
            value={
              cfg.soft_regret_weight !== undefined && cfg.soft_regret_weight !== null
                ? `${cfg.soft_regret_weight} (T=${formatNum(cfg.soft_regret_temperature, 3)})`
                : missing
            }
          />
          <KeyValueRow
            label={copy.training.targetUpdateFreq}
            value={formatValueOrMissing(cfg.target_update_freq, missing)}
          />
          <KeyValueRow label={copy.training.tau} value={formatValueOrMissing(cfg.tau, missing)} />
          <KeyValueRow
            label={copy.training.doubleDqn}
            value={
              cfg.use_double_dqn === undefined || cfg.use_double_dqn === null
                ? missing
                : cfg.use_double_dqn
                  ? copy.architecture.enabled
                  : copy.architecture.disabled
            }
            mono={false}
          />
          <KeyValueRow label={copy.training.exploration} value={explorationText} />
          <KeyValueRow label={copy.training.replayConfig} value={replayText} />
        </dl>
      </PanelSurface>

      <PanelSurface>
        <h3 className="mb-4 font-display text-base font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
          {copy.training.curveTitle}
        </h3>
        {curveMeta ? (
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curveMeta.rows}>
                <CartesianGrid strokeDasharray="3 3" stroke={chart.gridStroke} />
                <XAxis dataKey={curveMeta.xKey} tick={{ fill: chart.tickFill, fontSize: 11 }} />
                <YAxis tick={{ fill: chart.tickFill, fontSize: 11 }} />
                <Tooltip contentStyle={chart.tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                {curveMeta.kind === 'supervised' ? (
                  <>
                    <Line
                      type="monotone"
                      dataKey="train_loss"
                      name="Train Loss"
                      stroke={chart.pine}
                      dot={false}
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="val_loss"
                      name="Val Loss"
                      stroke={chart.gold}
                      dot={false}
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="val_mean_ev_regret"
                      name="Val Mean Regret"
                      stroke={chart.crimson}
                      dot={false}
                      strokeWidth={1.75}
                    />
                  </>
                ) : (
                  <>
                    <Line
                      type="monotone"
                      dataKey="avg_reward_units"
                      name="Avg Reward / EV (units)"
                      stroke={chart.pine}
                      dot={false}
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="mean_loss"
                      name="Mean Loss"
                      stroke={chart.gold}
                      dot={false}
                      strokeWidth={1.75}
                    />
                  </>
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <EmptyState message={copy.training.noCurve} />
        )}
      </PanelSurface>
    </div>
  );
}
