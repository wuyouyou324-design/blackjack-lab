import { ApiError, buildApiUrl } from './client';
import type {
  CheckpointDetailResponse,
  CheckpointSummary,
  EvaluationSuiteSummary,
  ModelComparisonResponse,
  ModelDetail,
  ModelLabOverview,
  ModelParametersResponse,
  ModelSummary,
  PaginatedResponse,
} from '../types/modelLab';

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(buildApiUrl(path), {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  });

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const payload = (await res.json()) as { detail?: string };
      if (payload.detail) {
        message = payload.detail;
      }
    } catch {
      // Fallback to HTTP status message
    }
    throw new ApiError(message, res.status);
  }

  return (await res.json()) as T;
}

export function fetchModelLabOverview(signal?: AbortSignal): Promise<ModelLabOverview> {
  return getJson<ModelLabOverview>('/api/model-lab/overview', signal);
}

export interface ModelListQuery {
  family?: string;
  version?: string;
  seed?: number | null;
  search?: string;
  includeReference?: boolean;
  page?: number;
  pageSize?: number;
}

export function fetchModelLabModels(
  query: ModelListQuery = {},
  signal?: AbortSignal,
): Promise<PaginatedResponse<ModelSummary>> {
  const params = new URLSearchParams();
  if (query.family) params.set('family', query.family);
  if (query.version) params.set('version', query.version);
  if (query.seed !== undefined && query.seed !== null) params.set('seed', String(query.seed));
  if (query.search && query.search.trim()) params.set('search', query.search.trim());
  if (query.includeReference !== undefined) {
    params.set('include_reference', String(query.includeReference));
  }
  if (query.page) params.set('page', String(query.page));
  if (query.pageSize) params.set('page_size', String(query.pageSize));
  const qs = params.toString();
  return getJson<PaginatedResponse<ModelSummary>>(`/api/model-lab/models${qs ? `?${qs}` : ''}`, signal);
}

export function fetchModelLabDetail(modelId: string, signal?: AbortSignal): Promise<ModelDetail> {
  return getJson<ModelDetail>(`/api/model-lab/models/${encodeURIComponent(modelId)}`, signal);
}

export function fetchModelLabParameters(
  modelId: string,
  network: 'online' | 'target' = 'online',
  signal?: AbortSignal,
): Promise<ModelParametersResponse> {
  const params = new URLSearchParams({ network });
  return getJson<ModelParametersResponse>(
    `/api/model-lab/models/${encodeURIComponent(modelId)}/parameters?${params.toString()}`,
    signal,
  );
}

export interface CheckpointListQuery {
  family?: string;
  version?: string;
  role?: string;
  seed?: number | null;
  page?: number;
  pageSize?: number;
}

export function fetchModelLabCheckpoints(
  query: CheckpointListQuery = {},
  signal?: AbortSignal,
): Promise<PaginatedResponse<CheckpointSummary>> {
  const params = new URLSearchParams();
  if (query.family) params.set('family', query.family);
  if (query.version) params.set('version', query.version);
  if (query.role) params.set('role', query.role);
  if (query.seed !== undefined && query.seed !== null) params.set('seed', String(query.seed));
  if (query.page) params.set('page', String(query.page));
  if (query.pageSize) params.set('page_size', String(query.pageSize));
  const qs = params.toString();
  return getJson<PaginatedResponse<CheckpointSummary>>(
    `/api/model-lab/checkpoints${qs ? `?${qs}` : ''}`,
    signal,
  );
}

export function fetchCheckpointInspection(
  checkpointId: string,
  signal?: AbortSignal,
): Promise<CheckpointDetailResponse> {
  return getJson<CheckpointDetailResponse>(
    `/api/model-lab/checkpoints/${encodeURIComponent(checkpointId)}`,
    signal,
  );
}

export function fetchModelLabEvaluations(
  signal?: AbortSignal,
): Promise<{ items: EvaluationSuiteSummary[] }> {
  return getJson<{ items: EvaluationSuiteSummary[] }>('/api/model-lab/evaluations', signal);
}

export function fetchModelComparison(
  suiteId: string,
  models?: string[],
  secondarySuiteId?: string,
  signal?: AbortSignal,
): Promise<ModelComparisonResponse> {
  const params = new URLSearchParams({ suite_id: suiteId });
  if (models && models.length > 0) {
    params.set('models', models.join(','));
  }
  if (secondarySuiteId) {
    params.set('secondary_suite_id', secondarySuiteId);
  }
  return getJson<ModelComparisonResponse>(`/api/model-lab/compare?${params.toString()}`, signal);
}
