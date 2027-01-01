import type { PlayerAction } from '../types/blackjack';

export interface MistakeRecord {
  id: string;
  playerKey: string;
  dealerUpcard: string;
  chosenAction: PlayerAction;
  recommendedAction: PlayerAction;
  evLossPercent: number;
  playerCards: string[];
}

export interface TrainerStats {
  totalDecisions: number;
  correctDecisions: number;
  totalEvLossPercent: number;
  mistakes: MistakeRecord[];
}

export const TRAINER_STORAGE_KEY = 'blackjack_lab_trainer_stats_v1';
export const EMPTY_TRAINER_STATS: TrainerStats = {
  totalDecisions: 0,
  correctDecisions: 0,
  totalEvLossPercent: 0,
  mistakes: [],
};

export function sanitizeTrainerStats(raw: unknown): TrainerStats {
  if (!raw || typeof raw !== 'object') {
    return { ...EMPTY_TRAINER_STATS, mistakes: [] };
  }
  const parsed = raw as Partial<TrainerStats>;
  if (
    typeof parsed.totalDecisions === 'number' &&
    Number.isFinite(parsed.totalDecisions) &&
    typeof parsed.correctDecisions === 'number' &&
    Number.isFinite(parsed.correctDecisions) &&
    typeof parsed.totalEvLossPercent === 'number' &&
    Number.isFinite(parsed.totalEvLossPercent) &&
    Array.isArray(parsed.mistakes)
  ) {
    return {
      totalDecisions: Math.max(0, parsed.totalDecisions),
      correctDecisions: Math.max(0, parsed.correctDecisions),
      totalEvLossPercent: Math.max(0, parsed.totalEvLossPercent),
      mistakes: parsed.mistakes.slice(0, 12),
    };
  }
  return { ...EMPTY_TRAINER_STATS, mistakes: [] };
}

export function loadTrainerStats(): TrainerStats {
  if (typeof window === 'undefined') {
    return { ...EMPTY_TRAINER_STATS, mistakes: [] };
  }
  try {
    const raw = window.localStorage.getItem(TRAINER_STORAGE_KEY);
    if (!raw) return { ...EMPTY_TRAINER_STATS, mistakes: [] };
    return sanitizeTrainerStats(JSON.parse(raw));
  } catch {
    return { ...EMPTY_TRAINER_STATS, mistakes: [] };
  }
}
