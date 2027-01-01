export const MP_BANKROLL_STORAGE_KEY = 'blackjack_lab_mp_bankroll_v1';
export const MP_SESSION_STORAGE_KEY = 'blackjack_lab_mp_session_v1';
export const DEFAULT_BANKROLL = 1000;
export const BET_PRESETS = [10, 25, 50, 100, 250] as const;

export interface StoredRoomSession {
  roomCode: string;
  playerId: string;
  playerToken: string;
}

export function loadSavedRoomSession(): StoredRoomSession | null {
  try {
    const raw = window.localStorage.getItem(MP_SESSION_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredRoomSession>;
    if (
      typeof parsed?.roomCode === 'string' &&
      parsed.roomCode.trim().length > 0 &&
      typeof parsed?.playerId === 'string' &&
      parsed.playerId.trim().length > 0 &&
      typeof parsed?.playerToken === 'string' &&
      parsed.playerToken.trim().length > 0
    ) {
      return {
        roomCode: parsed.roomCode.trim().toUpperCase(),
        playerId: parsed.playerId.trim(),
        playerToken: parsed.playerToken,
      };
    }
    return null;
  } catch {
    return null;
  }
}

export function hasSavedMultiplayerSession(): boolean {
  return loadSavedRoomSession() !== null;
}

export function saveRoomSession(session: StoredRoomSession): void {
  try {
    window.localStorage.setItem(MP_SESSION_STORAGE_KEY, JSON.stringify(session));
  } catch {
    // Ignore storage quota/privacy restrictions
  }
}

export function clearRoomSession(): void {
  try {
    window.localStorage.removeItem(MP_SESSION_STORAGE_KEY);
  } catch {
    // Ignore storage access errors
  }
}

export function loadSavedBankroll(): number {
  try {
    const raw = window.localStorage.getItem(MP_BANKROLL_STORAGE_KEY);
    if (!raw) return DEFAULT_BANKROLL;
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 1000000) {
      return Math.round(parsed * 100) / 100;
    }
  } catch {
    // Ignore storage unavailability
  }
  return DEFAULT_BANKROLL;
}

export function pickDefaultBet(bankroll: number): number {
  const effective = bankroll > 0 ? bankroll : DEFAULT_BANKROLL;
  if (effective >= 50) return 50;
  const fitting = [...BET_PRESETS].reverse().find((preset) => preset <= effective);
  return fitting ?? Math.max(1, Math.floor(effective));
}

export function saveBankrollToStorage(amount: number): void {
  try {
    if (Number.isFinite(amount) && amount >= 0) {
      window.localStorage.setItem(MP_BANKROLL_STORAGE_KEY, String(Math.round(amount * 100) / 100));
    }
  } catch {
    // Ignore storage unavailability
  }
}
