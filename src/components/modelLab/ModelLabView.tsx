import { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import {
  fetchModelLabCheckpoints,
  fetchModelLabDetail,
  fetchModelLabEvaluations,
  fetchModelLabModels,
  fetchModelLabOverview,
  fetchModelLabParameters,
} from '../../api/modelLab';
import { usePreferences } from '../../contexts/PreferencesContext';
import { getModelLabCopy } from '../../i18n/modelLabTranslations';
import type {
  CheckpointSummary,
  EvaluationSuiteSummary,
  ModelDetail,
  ModelLabOverview,
  ModelParametersResponse,
  ModelSummary,
} from '../../types/modelLab';
import { formatDuration, formatNum, formatTimestamp } from '../../utils/modelLabFormat';
import { ArchitectureExplorerPanel } from './ArchitectureExplorerPanel';
import { CheckpointManagerPanel } from './CheckpointManagerPanel';
import { ModelExplorerPanel } from './ModelExplorerPanel';
import {
  ErrorState,
  LoadingState,
  MetricCell,
  PanelSurface,
} from './ModelLabShared';
import { ParametersWeightsPanel } from './ParametersWeightsPanel';
import { PerformanceDashboardPanel } from './PerformanceDashboardPanel';
import { TrainingConfigPanel } from './TrainingConfigPanel';

import type { ModelLabSubTab } from '../../utils/routing';

interface ModelLabViewProps {
  refreshSignal?: number;
  initialSubTab?: ModelLabSubTab;
  initialModelId?: string | null;
  onRouteChange?: (next: { modelId: string | null; subTab: ModelLabSubTab }) => void;
}

const MODELS_PAGE_SIZE = 10;
const CHECKPOINTS_PAGE_SIZE = 10;

export function ModelLabView({
  refreshSignal = 0,
  initialSubTab = 'explorer',
  initialModelId = null,
  onRouteChange,
}: ModelLabViewProps) {
  const { locale } = usePreferences();
  const copy = getModelLabCopy(locale);

  const [subTab, setSubTab] = useState<ModelLabSubTab>(initialSubTab);
  const [reloadTick, setReloadTick] = useState(0);

  // Overview state
  const [overview, setOverview] = useState<ModelLabOverview | null>(null);
  const [overviewLoading, setOverviewLoading] = useState(true);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  // Model Explorer state
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [modelsTotal, setModelsTotal] = useState(0);
  const [modelsPage, setModelsPage] = useState(1);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [familyFilter, setFamilyFilter] = useState('');
  const [versionFilter, setVersionFilter] = useState('');
  const [seedFilter, setSeedFilter] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [includeReference, setIncludeReference] = useState(true);

  // Selected Model Detail & Parameters state
  const [selectedModelId, setSelectedModelId] = useState<string | null>(initialModelId);
  const [modelDetail, setModelDetail] = useState<ModelDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  const [dqnNetwork, setDqnNetwork] = useState<'online' | 'target'>('online');
  const [paramsData, setParamsData] = useState<ModelParametersResponse | null>(null);
  const [paramsLoading, setParamsLoading] = useState(false);
  const [paramsError, setParamsError] = useState<string | null>(null);

  // Checkpoints state
  const [checkpoints, setCheckpoints] = useState<CheckpointSummary[]>([]);
  const [checkpointsTotal, setCheckpointsTotal] = useState(0);
  const [checkpointsPage, setCheckpointsPage] = useState(1);
  const [checkpointsLoading, setCheckpointsLoading] = useState(false);
  const [checkpointsError, setCheckpointsError] = useState<string | null>(null);
  const [ckptFamilyFilter, setCkptFamilyFilter] = useState('');
  const [ckptRoleFilter, setCkptRoleFilter] = useState('');

  // Evaluations state
  const [suites, setSuites] = useState<EvaluationSuiteSummary[]>([]);
  const [suitesLoading, setSuitesLoading] = useState(false);
  const [suitesError, setSuitesError] = useState<string | null>(null);

  // External refresh signal from App header CTA
  useEffect(() => {
    if (refreshSignal > 0) setReloadTick((t) => t + 1);
  }, [refreshSignal]);

  // Sync URL deep-link changes back to parent router
  useEffect(() => {
    onRouteChange?.({ modelId: selectedModelId, subTab });
  }, [selectedModelId, subTab, onRouteChange]);

  // Load Overview
  useEffect(() => {
    const controller = new AbortController();
    setOverviewLoading(true);
    setOverviewError(null);
    fetchModelLabOverview(controller.signal)
      .then((res) => setOverview(res))
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setOverviewError(err instanceof Error ? err.message : 'Failed to load Model Lab overview');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setOverviewLoading(false);
      });
    return () => controller.abort();
  }, [reloadTick]);

  // Load Models List
  useEffect(() => {
    const controller = new AbortController();
    setModelsLoading(true);
    setModelsError(null);
    fetchModelLabModels(
      {
        family: familyFilter || undefined,
        version: versionFilter || undefined,
        seed: seedFilter ? Number(seedFilter) : null,
        search: searchQuery || undefined,
        includeReference,
        page: modelsPage,
        pageSize: MODELS_PAGE_SIZE,
      },
      controller.signal,
    )
      .then((res) => {
        setModels(res.items);
        setModelsTotal(res.total);
        setSelectedModelId((prev) => {
          if (prev) return prev;
          return res.items[0]?.model_id ?? null;
        });
      })
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setModelsError(err instanceof Error ? err.message : 'Failed to load models');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setModelsLoading(false);
      });
    return () => controller.abort();
  }, [familyFilter, versionFilter, seedFilter, searchQuery, includeReference, modelsPage, reloadTick]);

  // Load Selected Model Detail
  useEffect(() => {
    if (!selectedModelId) {
      setModelDetail(null);
      return;
    }
    const controller = new AbortController();
    setModelDetail(null);
    setDetailLoading(true);
    setDetailError(null);
    fetchModelLabDetail(selectedModelId, controller.signal)
      .then((res) => setModelDetail(res))
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setDetailError(err instanceof Error ? err.message : 'Failed to load model details');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setDetailLoading(false);
      });
    return () => controller.abort();
  }, [selectedModelId, reloadTick]);

  // Load Selected Model Parameters when Parameters tab active (lazy)
  useEffect(() => {
    if (!selectedModelId) {
      setParamsData(null);
      return;
    }
    if (subTab !== 'parameters') return;
    const controller = new AbortController();
    setParamsData(null);
    setParamsLoading(true);
    setParamsError(null);
    fetchModelLabParameters(selectedModelId, dqnNetwork, controller.signal)
      .then((res) => setParamsData(res))
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setParamsError(err instanceof Error ? err.message : 'Failed to inspect parameters');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setParamsLoading(false);
      });
    return () => controller.abort();
  }, [subTab, selectedModelId, dqnNetwork, reloadTick]);

  // Load Checkpoints when Checkpoints tab active
  useEffect(() => {
    if (subTab !== 'checkpoints') return;
    const controller = new AbortController();
    setCheckpointsLoading(true);
    setCheckpointsError(null);
    fetchModelLabCheckpoints(
      {
        family: ckptFamilyFilter || undefined,
        role: ckptRoleFilter || undefined,
        page: checkpointsPage,
        pageSize: CHECKPOINTS_PAGE_SIZE,
      },
      controller.signal,
    )
      .then((res) => {
        setCheckpoints(res.items);
        setCheckpointsTotal(res.total);
      })
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setCheckpointsError(err instanceof Error ? err.message : 'Failed to load checkpoints');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setCheckpointsLoading(false);
      });
    return () => controller.abort();
  }, [subTab, ckptFamilyFilter, ckptRoleFilter, checkpointsPage, reloadTick]);

  // Load Evaluations when Performance tab active
  useEffect(() => {
    if (subTab !== 'performance') return;
    const controller = new AbortController();
    setSuitesLoading(true);
    setSuitesError(null);
    fetchModelLabEvaluations(controller.signal)
      .then((res) => setSuites(res.items))
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setSuitesError(err instanceof Error ? err.message : 'Failed to load evaluation suites');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setSuitesLoading(false);
      });
    return () => controller.abort();
  }, [subTab, reloadTick]);

  const handleSelectModel = useCallback((modelId: string) => {
    setSelectedModelId(modelId);
    setDqnNetwork('online');
  }, []);

  const handleRefresh = useCallback(() => {
    setReloadTick((t) => t + 1);
  }, []);

  const clearFilters = useCallback(() => {
    setFamilyFilter('');
    setVersionFilter('');
    setSeedFilter('');
    setSearchQuery('');
    setIncludeReference(true);
    setModelsPage(1);
  }, []);

  const subTabs: Array<{ id: ModelLabSubTab; label: string }> = [
    { id: 'explorer', label: copy.tabs.explorer },
    { id: 'architecture', label: copy.tabs.architecture },
    { id: 'parameters', label: copy.tabs.parameters },
    { id: 'training', label: copy.tabs.training },
    { id: 'checkpoints', label: copy.tabs.checkpoints },
    { id: 'performance', label: copy.tabs.performance },
  ];

  const isSelectedDqn = modelDetail?.model_family === 'deep_rl';

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-semibold tracking-tight text-mc-ink dark:text-mc-ivory sm:text-3xl">
            {copy.title}
          </h2>
          <p className="mt-1.5 max-w-3xl text-sm leading-relaxed text-[#5F564B] dark:text-[#9CB0A6]">
            {copy.subtitle}
          </p>
        </div>
        <button
          type="button"
          onClick={handleRefresh}
          className="inline-flex min-h-[40px] items-center gap-2 rounded-lg border border-mc-border bg-mc-ivory px-3.5 py-2 text-xs font-semibold text-mc-ink transition-colors hover:bg-mc-canvas dark:border-mc-border-dark dark:bg-[#0D1A15] dark:text-mc-canvas dark:hover:bg-[#162B22] whitespace-nowrap shrink-0"
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          <span>{copy.refresh}</span>
        </button>
      </div>

      {/* Dynamic Registry KPIs */}
      {overviewLoading ? (
        <LoadingState message={copy.loading} />
      ) : overviewError ? (
        <ErrorState message={overviewError} retryLabel={copy.retry} onRetry={handleRefresh} />
      ) : overview ? (
        <div className="space-y-4">
          <PanelSurface>
            <div className="grid grid-cols-2 gap-5 sm:grid-cols-3 lg:grid-cols-6">
              <MetricCell label={copy.kpi.artifacts} value={overview.trained_model_artifacts} />
              <MetricCell
                label={copy.kpi.families}
                value={overview.model_family_count_trained}
                sub={copy.kpi.trainedFamiliesSub(
                  overview.model_family_count_trained,
                  overview.model_family_count_total,
                )}
              />
              <MetricCell label={copy.kpi.versions} value={overview.trained_model_version_count} />
              <MetricCell
                label={copy.kpi.checkpoints}
                value={`${overview.available_checkpoints}/${overview.total_checkpoints_indexed}`}
                sub={copy.kpi.checkpointSub(overview.missing_checkpoints)}
              />
              <MetricCell label={copy.kpi.datasets} value={overview.dataset_count} />
              <MetricCell label={copy.kpi.evalReports} value={overview.evaluation_report_count} />
            </div>
          </PanelSurface>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {overview.latest_training_run && (
              <PanelSurface className="p-4 sm:p-5">
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="text-xs font-medium text-[#695F53] dark:text-[#8FA59A]">
                      {copy.latest.trainingTitle}
                    </div>
                    <div className="mt-1 truncate font-display text-base font-semibold text-mc-ink dark:text-mc-ivory">
                      {overview.latest_training_run.display_name}
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[11px] text-[#5F564B] dark:text-[#9CB0A6]">
                      <span>{overview.latest_training_run.model_version}</span>
                      <span aria-hidden="true">·</span>
                      <span>
                        {copy.latest.seed} {overview.latest_training_run.seed ?? '—'}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>
                        {copy.latest.duration}{' '}
                        {formatDuration(overview.latest_training_run.training_time_sec)}
                      </span>
                    </div>
                    <div className="mt-1 font-mono text-[11px] text-[#695F53] dark:text-[#8FA59A]">
                      {formatTimestamp(overview.latest_training_run.created_at_utc, copy.notProvided)} UTC
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      const runId = overview.latest_training_run?.run_id;
                      if (runId) {
                        handleSelectModel(runId);
                        setSubTab('training');
                      }
                    }}
                    className="min-h-[40px] shrink-0 rounded-lg border border-mc-border px-3 text-xs font-semibold text-mc-pine transition-colors hover:bg-mc-canvas dark:border-mc-border-dark dark:text-mc-gold-bright dark:hover:bg-[#162B22] whitespace-nowrap"
                  >
                    {copy.latest.inspectBtn}
                  </button>
                </div>
              </PanelSurface>
            )}

            {overview.latest_evaluation && (
              <PanelSurface className="p-4 sm:p-5">
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="text-xs font-medium text-[#695F53] dark:text-[#8FA59A]">
                      {copy.latest.evalTitle}
                    </div>
                    <div className="mt-1 truncate font-display text-base font-semibold text-mc-ink dark:text-mc-ivory">
                      {overview.latest_evaluation.model_version}
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[11px] text-[#5F564B] dark:text-[#9CB0A6]">
                      <span>{overview.latest_evaluation.dataset_id ?? '—'}</span>
                      <span aria-hidden="true">·</span>
                      <span>{overview.latest_evaluation.dataset_split ?? '—'}</span>
                      <span aria-hidden="true">·</span>
                      <span>
                        {copy.latest.states}{' '}
                        {overview.latest_evaluation.n_states?.toLocaleString() ?? '—'}
                      </span>
                    </div>
                    {overview.latest_evaluation.model_mean_regrets && (
                      <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-[#3A332B] dark:text-[#C7D3CC]">
                        {Object.entries(overview.latest_evaluation.model_mean_regrets)
                          .slice(0, 4)
                          .map(([name, val]) => (
                            <span key={name}>
                              {name}: {formatNum(val, 4)}
                            </span>
                          ))}
                      </div>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => setSubTab('performance')}
                    className="min-h-[40px] shrink-0 rounded-lg border border-mc-border px-3 text-xs font-semibold text-mc-pine transition-colors hover:bg-mc-canvas dark:border-mc-border-dark dark:text-mc-gold-bright dark:hover:bg-[#162B22] whitespace-nowrap"
                  >
                    {copy.latest.inspectBtn}
                  </button>
                </div>
              </PanelSurface>
            )}
          </div>
        </div>
      ) : null}

      {/* Sub-navigation Tabs */}
      <div
        role="tablist"
        aria-label="Model Lab Sections"
        className="flex gap-1 overflow-x-auto border-b border-mc-border pb-px dark:border-mc-border-dark"
      >
        {subTabs.map((tab) => {
          const active = subTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setSubTab(tab.id)}
              className={`min-h-[42px] shrink-0 border-b-2 px-4 text-xs font-semibold transition-colors whitespace-nowrap sm:text-sm ${
                active
                  ? 'border-mc-pine text-mc-pine dark:border-mc-gold-bright dark:text-mc-gold-bright'
                  : 'border-transparent text-[#5F564B] hover:text-mc-ink dark:text-[#9CB0A6] dark:hover:text-mc-ivory'
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Active Model Context Strip (for model-scoped tabs) */}
      {(subTab === 'architecture' || subTab === 'parameters' || subTab === 'training') &&
        modelDetail && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-mc-border bg-mc-canvas/70 px-4 py-2.5 text-xs dark:border-mc-border-dark dark:bg-[#0D1A15]">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
              <span className="font-semibold text-mc-ink dark:text-mc-ivory">
                {modelDetail.display_name}
              </span>
              <span aria-hidden="true" className="text-[#8E8272]">
                ·
              </span>
              <span className="text-[#5F564B] dark:text-[#9CB0A6]">{modelDetail.family_label}</span>
              <span aria-hidden="true" className="text-[#8E8272]">
                ·
              </span>
              <span className="font-mono text-[#5F564B] dark:text-[#9CB0A6]">
                {modelDetail.model_version}
              </span>
              {modelDetail.seed !== null && (
                <>
                  <span aria-hidden="true" className="text-[#8E8272]">
                    ·
                  </span>
                  <span className="font-mono text-[#5F564B] dark:text-[#9CB0A6]">
                    seed {modelDetail.seed}
                  </span>
                </>
              )}
            </div>
            <button
              type="button"
              onClick={() => setSubTab('explorer')}
              className="font-medium text-mc-pine underline-offset-2 hover:underline dark:text-mc-gold-bright"
            >
              {copy.extras.switchModel}
            </button>
          </div>
        )}

      {/* Tab Content */}
      {subTab === 'explorer' &&
        (modelsError ? (
          <ErrorState message={modelsError} retryLabel={copy.retry} onRetry={handleRefresh} />
        ) : overview ? (
          <ModelExplorerPanel
            overview={overview}
            modelsPage={{
              items: models,
              total: modelsTotal,
              page: modelsPage,
              page_size: MODELS_PAGE_SIZE,
            }}
            selectedModelId={selectedModelId}
            familyFilter={familyFilter}
            versionFilter={versionFilter}
            seedFilter={seedFilter}
            searchQuery={searchQuery}
            includeReference={includeReference}
            page={modelsPage}
            loading={modelsLoading}
            onFamilyChange={(v) => {
              setFamilyFilter(v);
              setModelsPage(1);
            }}
            onVersionChange={(v) => {
              setVersionFilter(v);
              setModelsPage(1);
            }}
            onSeedChange={(v) => {
              setSeedFilter(v);
              setModelsPage(1);
            }}
            onSearchChange={(v) => {
              setSearchQuery(v);
              setModelsPage(1);
            }}
            onIncludeReferenceChange={(v) => {
              setIncludeReference(v);
              setModelsPage(1);
            }}
            onClearFilters={clearFilters}
            onPageChange={setModelsPage}
            onSelectModel={(id, openArch) => {
              handleSelectModel(id);
              if (openArch !== false) setSubTab('architecture');
            }}
          />
        ) : overviewLoading ? (
          <LoadingState message={copy.loading} />
        ) : null)}

      {subTab === 'architecture' &&
        (detailLoading ? (
          <LoadingState message={copy.loading} />
        ) : detailError ? (
          <ErrorState message={detailError} retryLabel={copy.retry} onRetry={handleRefresh} />
        ) : (
          <ArchitectureExplorerPanel detail={modelDetail} />
        ))}

      {subTab === 'parameters' && (
        <ParametersWeightsPanel
          data={paramsData}
          loading={paramsLoading}
          error={paramsError}
          network={dqnNetwork}
          isDqn={isSelectedDqn}
          onNetworkChange={setDqnNetwork}
          onRetry={handleRefresh}
        />
      )}

      {subTab === 'training' &&
        (detailLoading ? (
          <LoadingState message={copy.loading} />
        ) : detailError ? (
          <ErrorState message={detailError} retryLabel={copy.retry} onRetry={handleRefresh} />
        ) : (
          <TrainingConfigPanel detail={modelDetail} />
        ))}

      {subTab === 'checkpoints' && (
        <CheckpointManagerPanel
          items={checkpoints}
          total={checkpointsTotal}
          page={checkpointsPage}
          pageSize={CHECKPOINTS_PAGE_SIZE}
          loading={checkpointsLoading}
          error={checkpointsError}
          families={overview?.families ?? []}
          familyFilter={ckptFamilyFilter}
          roleFilter={ckptRoleFilter}
          onFamilyChange={(v) => {
            setCkptFamilyFilter(v);
            setCheckpointsPage(1);
          }}
          onRoleChange={(v) => {
            setCkptRoleFilter(v);
            setCheckpointsPage(1);
          }}
          onPageChange={setCheckpointsPage}
          onRetry={handleRefresh}
        />
      )}

      {subTab === 'performance' && (
        <PerformanceDashboardPanel
          suites={suites}
          loadingSuites={suitesLoading}
          suitesError={suitesError}
          onRetrySuites={handleRefresh}
        />
      )}
    </div>
  );
}
