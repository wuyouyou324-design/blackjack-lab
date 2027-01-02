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
    const totalDecisions = Math.max(0, Math.floor(parsed.totalDecisions));
    const correctDecisions = Math.min(totalDecisions, Math.max(0, Math.floor(parsed.correctDecisions)));
    const mistakes = parsed.mistakes
      .filter((item): item is MistakeRecord => {
        if (!item || typeof item !== 'object') return false;
        const m = item as Partial<MistakeRecord>;
        return (
          typeof m.id === 'string' &&
          typeof m.playerKey === 'string' &&
          typeof m.dealerUpcard === 'string' &&
          typeof m.chosenAction === 'string' &&
          typeof m.recommendedAction === 'string' &&
          typeof m.evLossPercent === 'number' &&
          Number.isFinite(m.evLossPercent) &&
          Array.isArray(m.playerCards) &&
          m.playerCards.every((c) => typeof c === 'string')
        );
      })
      .slice(0, 12);
    return {
      totalDecisions,
      correctDecisions,
      totalEvLossPercent: Math.max(0, parsed.totalEvLossPercent),
      mistakes,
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
