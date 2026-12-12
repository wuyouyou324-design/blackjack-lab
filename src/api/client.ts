import type {
  CreateGameRequest,
  CreateGameResponse,
  GameStateResponse,
  MonteCarloRequest,
  MonteCarloResponse,
  PlayerAction,
  SpotAnalysisRequest,
  SpotAnalysisResponse,
  StrategyMatrixResponse,
} from '../types/blackjack';

async function requestJson<T>(url: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(url, {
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
    throw new Error(message);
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
