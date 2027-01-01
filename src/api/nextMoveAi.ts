import { ApiError, buildApiUrl } from './client';
import type {
  NextMoveCompareRequest,
  NextMoveCompareResponse,
} from '../types/nextMoveAi';

export async function compareNextMoveModels(
  payload: NextMoveCompareRequest,
  signal?: AbortSignal,
): Promise<NextMoveCompareResponse> {
  const res = await fetch(buildApiUrl('/api/next-move/compare'), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody.detail) {
        message = errBody.detail;
      }
    } catch {
      // Keep status fallback
    }
    throw new ApiError(message, res.status);
  }

  return (await res.json()) as NextMoveCompareResponse;
}
