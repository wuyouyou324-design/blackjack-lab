import { useMemo, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Info,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import { usePreferences } from '../contexts/PreferencesContext';
import { getNextMoveAiCopy } from '../i18n/nextMoveAiTranslations';
import { formatActionName } from '../i18n/translations';
import type { NextMoveCompareResponse } from '../types/nextMoveAi';
import { buildCiBounds, formatNum, formatPct, formatSigned } from '../utils/modelLabFormat';

interface NextMoveModelComparisonProps {
  data: NextMoveCompareResponse | null;
  loading: boolean;
  error: string | null;
}

const HAND_CATEGORY_ORDER = [
  'hard_4_11',
  'hard_12_16',
  'hard_17_21',
  'soft',
  'pair',
  'split_subhand',
];

export function NextMoveModelComparison({
  data,
  loading,
  error,
}: NextMoveModelComparisonProps) {
  const { locale } = usePreferences();
  const copy = getNextMoveAiCopy(locale);
  const currentCategory = data?.shared_public_state.hand_category ?? 'hard_12_16';
  const [selectedCategory, setSelectedCategory] = useState<string | null>(null);
  const activeCategory = selectedCategory ?? currentCategory;

  const availableCategories = useMemo(() => {
    if (!data) return [];
    const found = new Set<string>();
    for (const m of data.models) {
      if (m.benchmark?.hand_categories) {
        Object.keys(m.benchmark.hand_categories).forEach((k) => found.add(k));
      }
    }
    return HAND_CATEGORY_ORDER.filter((k) => found.has(k));
  }, [data]);

  if (!data && !loading && !error) {
    return null;
  }

  return (
    <div className="space-y-6">
      {/* Live Synchronized Model Predictions */}
      <section className="rounded-xl border border-mc-border bg-mc-ivory p-4 transition-colors dark:border-mc-border-dark dark:bg-[#0B1612] sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-mc-linen pb-3.5 dark:border-mc-border-dark">
          <div>
            <h3 className="font-display text-lg font-semibold text-mc-ink dark:text-mc-ivory">
              {copy.sectionTitle}
            </h3>
            <p className="mt-1 max-w-3xl text-xs leading-relaxed text-[#5F564B] dark:text-[#9CB0A6]">
              {copy.sectionSubtitle}
            </p>
          </div>
          {data?.shared_public_state.dealer_hole_card_hidden && (
            <div className="inline-flex items-center gap-1.5 text-xs font-medium text-mc-pine dark:text-[#6EE7B7]">
              <ShieldCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{copy.publicMaskVerified}</span>
            </div>
          )}
        </div>

        {loading && !data ? (
          <div role="status" aria-live="polite" className="py-8 text-center text-xs text-[#5F564B] dark:text-[#9CB0A6]">
            {copy.loading}
          </div>
        ) : error && !data ? (
          <div
            role="alert"
            className="mt-4 flex items-start gap-2 rounded-lg border border-mc-crimson/35 bg-mc-crimson/8 px-4 py-3 text-xs text-[#7F141C] dark:border-[#F43F5E]/40 dark:bg-mc-crimson/15 dark:text-[#FECDD3]"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <span>
              {copy.errorPrefix}
              {error}
            </span>
          </div>
        ) : data ? (
          <>
            <div className="mt-4 grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
              {/* Oracle Reference Card */}
              <article className="flex flex-col rounded-xl border border-mc-gold/65 bg-mc-gold/8 p-4 dark:border-mc-gold-bright/45 dark:bg-mc-gold/10">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-[11px] font-semibold tracking-wide text-mc-gold-deep dark:text-mc-gold-bright">
                      {copy.oracleRole}
                    </div>
                    <h4 className="mt-0.5 truncate font-display text-base font-semibold text-mc-ink dark:text-mc-ivory">
                      {data.oracle.display_name}
                    </h4>
                    <div className="font-mono text-[11px] text-[#5F564B] dark:text-[#9CB0A6]">
                      {data.oracle.calculation_method ?? data.oracle.model_version}
                    </div>
                  </div>
                  <div className="flex items-center gap-1 font-mono text-[11px] tabular-nums text-[#5F564B] dark:text-[#9CB0A6] shrink-0">
                    <Clock className="h-3 w-3" aria-hidden="true" />
                    <span>{data.oracle.latency_ms.toFixed(2)} ms</span>
                  </div>
                </div>

                <div className="mt-3 flex items-baseline justify-between gap-2 border-t border-mc-gold/25 pt-3">
                  <span className="font-display text-xl font-bold text-mc-pine dark:text-mc-gold-bright">
                    {data.oracle.recommended_action
                      ? formatActionName(data.oracle.recommended_action, locale)
                      : copy.noActionLabel}
                  </span>
                  <span className="text-[11px] font-medium text-[#6F550F] dark:text-mc-gold-bright">
                    Benchmark
                  </span>
                </div>

                {Object.keys(data.oracle.action_evs).length > 0 && (
                  <div className="mt-3 border-t border-mc-gold/20 pt-2.5">
                    <div className="mb-1.5 text-[11px] font-medium text-[#5F564B] dark:text-[#9CB0A6]">
                      {copy.outputHeader.oracle_ev}
                    </div>
                    <div className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-xs tabular-nums">
                      {Object.entries(data.oracle.action_evs)
                        .sort((a, b) => b[1] - a[1])
                        .map(([action, val]) => (
                          <div key={action} className="flex items-center justify-between gap-2">
                            <span className="text-[#3A332B] dark:text-[#C7D3CC]">
                              {formatActionName(action, locale)}
                            </span>
                            <span className="font-semibold text-mc-ink dark:text-mc-ivory">
                              {formatSigned(val, 4)}
                            </span>
                          </div>
                        ))}
                    </div>
                  </div>
                )}
              </article>

              {/* Trained AI & Rule Baseline Cards */}
              {data.models.map((m) => {
                const isOk = m.status === 'ok';
                const agrees = m.agrees_with_oracle;
                const actionOutputs = Object.entries(m.action_outputs).sort((a, b) => b[1] - a[1]);
                const stateMeta = m.state_meta;
                const isTabular = m.family === 'tabular_rl';
                const isBasic = m.family === 'rule_based';

                return (
                  <article
                    key={m.model_id}
                    className={`flex flex-col rounded-xl border p-4 transition-colors ${
                      !isOk
                        ? 'border-mc-border bg-mc-canvas/60 dark:border-mc-border-dark dark:bg-mc-obsidian/60'
                        : agrees === true
                          ? 'border-mc-pine/30 bg-mc-pine/4 dark:border-[#2D9E7A]/40 dark:bg-mc-pine-light/15'
                          : agrees === false
                            ? 'border-mc-crimson/35 bg-mc-crimson/4 dark:border-[#F43F5E]/35 dark:bg-mc-crimson/10'
                            : 'border-mc-border bg-mc-canvas/40 dark:border-mc-border-dark dark:bg-[#0D1A15]'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="text-[11px] font-medium text-[#695F53] dark:text-[#8FA59A]">
                          {m.family_label}
                        </div>
                        <h4 className="mt-0.5 truncate font-display text-base font-semibold text-mc-ink dark:text-mc-ivory">
                          {m.display_name}
                        </h4>
                        <div className="truncate font-mono text-[11px] text-[#5F564B] dark:text-[#9CB0A6]">
                          {m.model_version}
                        </div>
                      </div>
                      {m.latency_ms !== null && (
                        <div className="flex items-center gap-1 font-mono text-[11px] tabular-nums text-[#5F564B] dark:text-[#9CB0A6] shrink-0">
                          <Clock className="h-3 w-3" aria-hidden="true" />
                          <span>{m.latency_ms.toFixed(2)} ms</span>
                        </div>
                      )}
                    </div>

                    <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-mc-linen pt-3 dark:border-mc-border-dark">
                      {isOk && m.predicted_action ? (
                        <span className="font-display text-xl font-bold text-mc-ink dark:text-mc-ivory">
                          {formatActionName(m.predicted_action, locale)}
                        </span>
                      ) : m.status === 'no_legal_action' ? (
                        <span className="text-sm font-medium text-[#5F564B] dark:text-[#9CB0A6]">
                          {copy.noActionLabel}
                        </span>
                      ) : (
                        <span className="text-sm font-medium text-mc-crimson dark:text-[#FDA4AF]">
                          {copy.unavailableLabel}
                        </span>
                      )}

                      {isOk && agrees !== null && (
                        <span
                          className={`inline-flex items-center gap-1 text-xs font-semibold ${
                            agrees
                              ? 'text-mc-pine dark:text-[#6EE7B7]'
                              : 'text-mc-crimson dark:text-[#FDA4AF]'
                          }`}
                        >
                          {agrees ? (
                            <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                          ) : (
                            <XCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                          )}
                          <span>{agrees ? copy.agreeLabel : copy.disagreeLabel}</span>
                        </span>
                      )}
                    </div>

                    {m.error && (
                      <p className="mt-2 text-xs text-mc-crimson dark:text-[#FDA4AF]">{m.error}</p>
                    )}

                    {/* Output values ONLY when genuinely provided by this model */}
                    {isOk && (
                      <div className="mt-3 border-t border-mc-linen/80 pt-2.5 dark:border-mc-border-dark/80">
                        <div className="mb-1.5 text-[11px] font-medium text-[#695F53] dark:text-[#8FA59A]">
                          {copy.outputHeader[m.output_kind]}
                        </div>
                        {actionOutputs.length > 0 ? (
                          <div className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-xs tabular-nums">
                            {actionOutputs.map(([action, val]) => (
                              <div key={action} className="flex items-center justify-between gap-2">
                                <span
                                  className={
                                    action === m.predicted_action
                                      ? 'font-semibold text-mc-pine dark:text-mc-gold-bright'
                                      : 'text-[#3A332B] dark:text-[#C7D3CC]'
                                  }
                                >
                                  {formatActionName(action, locale)}
                                </span>
                                <span
                                  className={
                                    action === m.predicted_action
                                      ? 'font-bold text-mc-ink dark:text-mc-ivory'
                                      : 'text-[#5F564B] dark:text-[#9CB0A6]'
                                  }
                                >
                                  {formatSigned(val, 4)}
                                </span>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <p className="text-[11px] text-[#695F53] dark:text-[#8FA59A]">
                            {locale === 'zh-TW' ? m.output_label_zh : m.output_label_en}
                          </p>
                        )}
                      </div>
                    )}

                    {/* Model-specific context footnotes */}
                    <div className="mt-auto pt-3 text-[11px] leading-relaxed text-[#695F53] dark:text-[#8FA59A]">
                      {isTabular && stateMeta && typeof stateMeta.state_visited === 'boolean' && (
                        <div className="mb-1 font-medium text-mc-gold-deep dark:text-mc-gold-bright">
                          {copy.tabularVisited(
                            Boolean(stateMeta.state_visited),
                            Number(stateMeta.visit_count ?? 0),
                          )}
                        </div>
                      )}
                      {isBasic && stateMeta && stateMeta.fallback_applied === true && (
                        <div className="mb-1 font-medium text-mc-gold-deep dark:text-mc-gold-bright">
                          {copy.basicFallback(
                            formatActionName(String(stateMeta.ideal_action ?? ''), locale),
                          )}
                        </div>
                      )}
                      <div>{locale === 'zh-TW' ? m.selection_note_zh : m.selection_note_en}</div>
                    </div>
                  </article>
                );
              })}
            </div>

            <div className="mt-4 flex items-start gap-2 rounded-lg border border-mc-border bg-mc-canvas/70 px-3.5 py-2.5 text-xs leading-relaxed text-[#5F564B] dark:border-mc-border-dark dark:bg-mc-obsidian/60 dark:text-[#9CB0A6]">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-mc-gold-deep dark:text-mc-gold-bright" aria-hidden="true" />
              <span>{copy.scaleWarning}</span>
            </div>
          </>
        ) : null}
      </section>

      {/* Offline Held-Out Evaluation Benchmark Summary */}
      {data?.benchmark_suite.available && (
        <section className="rounded-xl border border-mc-border bg-mc-ivory p-4 transition-colors dark:border-mc-border-dark dark:bg-[#0B1612] sm:p-6">
          <div className="flex flex-wrap items-start justify-between gap-2 border-b border-mc-linen pb-3.5 dark:border-mc-border-dark">
            <div>
              <h3 className="font-display text-base font-semibold text-mc-ink dark:text-mc-ivory">
                {copy.evalSectionTitle}
              </h3>
              <p className="mt-1 max-w-3xl text-xs leading-relaxed text-[#5F564B] dark:text-[#9CB0A6]">
                {copy.evalSectionSubtitle}
              </p>
            </div>
            <div className="space-y-0.5 text-right font-mono text-[11px] text-[#695F53] dark:text-[#8FA59A]">
              {data.v2_benchmark_suite?.available && (
                <div className="font-semibold text-mc-pine dark:text-mc-gold-bright">
                  {copy.suiteMeta(
                    data.v2_benchmark_suite.dataset_id ?? 'unseen_v2',
                    data.v2_benchmark_suite.n_states ?? 920,
                    data.v2_benchmark_suite.exact_states,
                    data.v2_benchmark_suite.hybrid_states,
                  )}
                </div>
              )}
              <div>
                {copy.suiteMeta(
                  data.benchmark_suite.dataset_id ?? 'unseen_eval_v1',
                  data.benchmark_suite.n_states ?? 150,
                  data.benchmark_suite.exact_states,
                  data.benchmark_suite.hybrid_states,
                )}
              </div>
            </div>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[760px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-mc-border text-[#5F564B] dark:border-mc-border-dark dark:text-[#9CB0A6]">
                  <th className="py-2.5 pr-4 font-semibold">{copy.colModel}</th>
                  <th className="py-2.5 pr-3 text-right font-semibold">{copy.colAgree}</th>
                  <th className="py-2.5 pr-3 text-right font-semibold">{copy.colMeanRegret}</th>
                  <th className="py-2.5 pr-3 text-right font-semibold">{copy.colMedianRegret}</th>
                  <th className="py-2.5 pr-3 text-right font-semibold">{copy.colP95Regret}</th>
                  <th className="py-2.5 pr-3 text-right font-semibold">{copy.colCi95}</th>
                  <th className="py-2.5 text-right font-semibold">{copy.colMaeRmse}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-mc-linen dark:divide-mc-border-dark/70">
                {data.models.map((m) => {
                  const b = m.benchmark;
                  return (
                    <tr key={`bench-${m.model_id}`}>
                      <td className="py-2.5 pr-4">
                        <div className="font-medium text-mc-ink dark:text-mc-ivory">
                          {m.display_name}
                        </div>
                        <div className="font-mono text-[11px] text-[#695F53] dark:text-[#8FA59A]">
                          {m.model_version}
                          {b?.suite_id ? ` · ${b.suite_id}` : ''}
                        </div>
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono font-semibold tabular-nums">
                        {formatPct(b?.oracle_agreement_rate, 1)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {formatNum(b?.mean_regret, 4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {formatNum(b?.median_regret, 4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {formatNum(b?.p95_regret, 4)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono text-[11px] tabular-nums text-[#5F564B] dark:text-[#9CB0A6]">
                        {buildCiBounds(b?.ci_95_low_bootstrap, b?.ci_95_high_bootstrap, 4)}
                      </td>
                      <td className="py-2.5 text-right font-mono text-[11px] tabular-nums">
                        {b?.ev_mae !== null && b?.ev_mae !== undefined
                          ? `${formatNum(b.ev_mae, 4)} / ${formatNum(b.ev_rmse, 4)}`
                          : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {availableCategories.length > 0 && (
            <div className="mt-6 border-t border-mc-linen pt-4 dark:border-mc-border-dark">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-sm font-semibold text-mc-ink dark:text-mc-ivory">
                  {copy.handCatTitle}
                </h4>
                <div className="flex flex-wrap gap-1.5">
                  {availableCategories.map((cat) => {
                    const isActive = activeCategory === cat;
                    const isCurrent = currentCategory === cat;
                    return (
                      <button
                        key={cat}
                        type="button"
                        onClick={() => setSelectedCategory(cat)}
                        className={`min-h-[40px] rounded-md border px-3 text-xs font-medium transition-colors whitespace-nowrap ${
                          isActive
                            ? 'border-mc-pine bg-mc-pine text-mc-ivory dark:border-mc-gold-bright dark:bg-mc-pine-light dark:text-mc-gold-bright'
                            : 'border-mc-border bg-mc-canvas text-[#3A332B] hover:bg-mc-linen dark:border-mc-border-dark dark:bg-mc-surface-dark dark:text-[#C7D3CC]'
                        }`}
                      >
                        {copy.handCatLabels[cat] ?? cat}
                        {isCurrent ? ` · ${copy.handCatCurrentTag}` : ''}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full min-w-[600px] border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-mc-border text-[#5F564B] dark:border-mc-border-dark dark:text-[#9CB0A6]">
                      <th className="py-2 pr-4 font-semibold">{copy.colModel}</th>
                      <th className="py-2 pr-3 text-right font-semibold">{copy.handCatCount}</th>
                      <th className="py-2 pr-3 text-right font-semibold">{copy.handCatAgree}</th>
                      <th className="py-2 pr-3 text-right font-semibold">{copy.handCatRegret}</th>
                      <th className="py-2 text-right font-semibold">{copy.colP95Regret}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-mc-linen dark:divide-mc-border-dark/70">
                    {data.models.map((m) => {
                      const catStats = m.benchmark?.hand_categories?.[activeCategory];
                      return (
                        <tr key={`cat-${m.model_id}`}>
                          <td className="py-2 pr-4 font-medium text-mc-ink dark:text-mc-ivory">
                            {m.display_name}
                          </td>
                          <td className="py-2 pr-3 text-right font-mono tabular-nums text-[#5F564B] dark:text-[#9CB0A6]">
                            {catStats?.n_states ?? '—'}
                          </td>
                          <td className="py-2 pr-3 text-right font-mono font-semibold tabular-nums">
                            {formatPct(catStats?.oracle_agreement_rate, 1)}
                          </td>
                          <td className="py-2 pr-3 text-right font-mono tabular-nums">
                            {formatNum(catStats?.mean_regret, 4)}
                          </td>
                          <td className="py-2 text-right font-mono tabular-nums">
                            {formatNum(catStats?.p95_regret, 4)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
