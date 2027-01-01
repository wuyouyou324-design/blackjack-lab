import type {
  AIComparisonRequest,
  AIComparisonResponse,
  AISimulateRequest,
  AISimulateResponse,
  CreateGameRequest,
  CreateGameResponse,
  CreateRoomRequest,
  DecisionAnalyzeRequest,
  DecisionAnalyzeResponse,
  GameStateResponse,
  JoinRoomRequest,
  MonteCarloRequest,
  MonteCarloResponse,
  PlayerAction,
  RoomJoinResponse,
  RoomSnapshot,
  SpotAnalysisRequest,
  SpotAnalysisResponse,
  StrategyAdvice,
  StrategyAdviceRequest,
  StrategyMatrixResponse,
} from '../types/blackjack';

function isUnifiedProxyHost(hostname: string): boolean {
  const host = hostname.toLowerCase();
  return (
    host === 'localhost' ||
    host === '127.0.0.1' ||
    host === '0.0.0.0' ||
    host === '::1' ||
    host === '[::1]' ||
    host.startsWith('ais-dev-') ||
    host.startsWith('ais-pre-')
  );
}

const rawApiBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? '').trim();
const configuredApiBaseUrl = rawApiBaseUrl.replace(/\/+$/, '').replace(/\/api$/i, '');

export function resolveApiBaseUrl(
  hostname?: string,
  envBaseUrl: string = configuredApiBaseUrl,
): string {
  const host = hostname ?? (typeof window !== 'undefined' ? window.location.hostname : '');
  if (host && isUnifiedProxyHost(host)) {
    return '';
  }
  return envBaseUrl.replace(/\/+$/, '').replace(/\/api$/i, '');
}

const API_BASE_URL = resolveApiBaseUrl();

export function buildApiUrl(path: string): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  return API_BASE_URL ? `${API_BASE_URL}${normalizedPath}` : normalizedPath;
}

export function buildWsUrl(path: string): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  if (API_BASE_URL) {
    const wsBase = API_BASE_URL.replace(/^https:/i, 'wss:').replace(/^http:/i, 'ws:');
    return `${wsBase}${normalizedPath}`;
  }
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}${normalizedPath}`;
}

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function requestJson<T>(path: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(buildApiUrl(path), {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers ?? {}),
    },
  });

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const payload = (await res.json()) as { detail?: string };
      if (payload.detail) {
        message = payload.detail;
      }
    } catch {
      // Fall back to status text
    }
    throw new ApiError(message, res.status);
  }

  return (await res.json()) as T;
}

export function createGameSession(payload: CreateGameRequest): Promise<CreateGameResponse> {
  return requestJson<CreateGameResponse>('/api/games', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function fetchGameState(
  gameId: string,
  token: string | null,
  viewerId?: string | null,
): Promise<GameStateResponse> {
  const query = viewerId ? `?viewer_id=${encodeURIComponent(viewerId)}` : '';
  const headers: Record<string, string> = token ? { Authorization: `Bearer ${token}` } : {};
  return requestJson<GameStateResponse>(`/api/games/${encodeURIComponent(gameId)}${query}`, {
    method: 'GET',
    headers,
  });
}

export function startNewRound(
  gameId: string,
  token: string,
  bets: number | Record<string, number>,
): Promise<GameStateResponse> {
  return requestJson<GameStateResponse>(`/api/games/${encodeURIComponent(gameId)}/round`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
    body: JSON.stringify({ bets }),
  });
}

export function submitPlayerAction(
  gameId: string,
  token: string,
  action: PlayerAction,
  playerId?: string,
): Promise<GameStateResponse> {
  return requestJson<GameStateResponse>(`/api/games/${encodeURIComponent(gameId)}/actions`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
    body: JSON.stringify({ action, player_id: playerId ?? null }),
  });
}

export function stepAITurn(gameId: string, token: string): Promise<GameStateResponse> {
  return requestJson<GameStateResponse>(`/api/games/${encodeURIComponent(gameId)}/ai-step`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
  });
}

export function simulateAIvsAI(
  gameId: string,
  token: string,
  payload: AISimulateRequest,
): Promise<AISimulateResponse> {
  return requestJson<AISimulateResponse>(`/api/games/${encodeURIComponent(gameId)}/ai-simulate`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
    body: JSON.stringify(payload),
  });
}

export function createMultiplayerRoom(payload: CreateRoomRequest): Promise<RoomJoinResponse> {
  return requestJson<RoomJoinResponse>('/api/rooms', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function joinMultiplayerRoom(
  roomCode: string,
  payload: JoinRoomRequest,
): Promise<RoomJoinResponse> {
  return requestJson<RoomJoinResponse>(`/api/rooms/${encodeURIComponent(roomCode.trim().toUpperCase())}/join`, {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function fetchMultiplayerRoom(
  roomCode: string,
  token?: string | null,
): Promise<RoomSnapshot> {
  const headers: Record<string, string> = token ? { Authorization: `Bearer ${token}` } : {};
  return requestJson<RoomSnapshot>(`/api/rooms/${encodeURIComponent(roomCode.trim().toUpperCase())}`, {
    method: 'GET',
    headers,
  });
}

export function compareAIStrategies(payload: AIComparisonRequest): Promise<AIComparisonResponse> {
  return requestJson<AIComparisonResponse>('/api/research/compare-ai', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function runMonteCarloSimulation(
  payload: MonteCarloRequest,
): Promise<MonteCarloResponse> {
  return requestJson<MonteCarloResponse>('/api/research/simulate', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function analyzeConditionalSpot(
  payload: SpotAnalysisRequest,
): Promise<SpotAnalysisResponse> {
  return requestJson<SpotAnalysisResponse>('/api/research/analyze-spot', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function fetchStrategyMatrix(
  standOnSoft17: boolean,
  allowDoubleAfterSplit: boolean,
): Promise<StrategyMatrixResponse> {
  const params = new URLSearchParams({
    stand_on_soft_17: String(standOnSoft17),
    allow_double_after_split: String(allowDoubleAfterSplit),
  });
  return requestJson<StrategyMatrixResponse>(`/api/research/strategy-matrix?${params.toString()}`);
}

export function analyzeDecisionV11(
  payload: DecisionAnalyzeRequest,
): Promise<DecisionAnalyzeResponse> {
  return requestJson<DecisionAnalyzeResponse>('/api/v1/decision/analyze', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function fetchStrategyAdvice(
  payload: StrategyAdviceRequest,
): Promise<StrategyAdvice> {
  return requestJson<StrategyAdvice>('/api/research/strategy-advice', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}
