import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'motion/react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Coins,
  Copy,
  Crown,
  LogOut,
  RefreshCw,
  RotateCcw,
  Shield,
  Users,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react';
import {
  ApiError,
  buildWsUrl,
  createMultiplayerRoom,
  fetchMultiplayerRoom,
  joinMultiplayerRoom,
} from '../api/client';
import {
  type AvatarId,
  AVATAR_OPTIONS,
  DEFAULT_DEALER_AVATAR_ID,
  getAvatarLabel,
  getDefaultAvatarForName,
  loadAvatarForName,
  resolveAvatar,
  saveAvatarForName,
} from '../constants/avatars';
import { usePreferences } from '../contexts/PreferencesContext';
import { formatOutcomeLabel } from '../i18n/translations';
import type {
  CardView,
  DealMode,
  HandOutcome,
  PlayerAction,
  PublicHandView,
  RoomRole,
  RoomSnapshot,
  RoomWsServerMessage,
} from '../types/blackjack';
import { playTone } from '../utils/sound';
import { ActiveTurnSpotlight } from './ActiveTurnSpotlight';
import { DeckStack } from './DeckStack';
import { PlayerAvatar } from './PlayerAvatar';
import { PlayingCard, PlayingCardBack, PlayingCardFace } from './PlayingCard';

interface FlyingDrawnCard {
  id: string;
  slotKey: string;
  card: CardView;
  startX: number;
  startY: number;
  endX: number;
  endY: number;
  width: number;
  height: number;
  endRotate: number;
  delay: number;
}

type WsConnectionStatus = 'idle' | 'connecting' | 'connected' | 'reconnecting' | 'disconnected';

const BET_PRESETS = [10, 25, 50, 100, 250];
const MAX_RECONNECT_ATTEMPTS = 6;
const DEFAULT_BANKROLL = 1000;
const MP_BANKROLL_STORAGE_KEY = 'blackjack_lab_mp_bankroll_v1';
export const MP_SESSION_STORAGE_KEY = 'blackjack_lab_mp_session_v1';

export function hasSavedMultiplayerSession(): boolean {
  return loadSavedRoomSession() !== null;
}

interface StoredRoomSession {
  roomCode: string;
  playerId: string;
  playerToken: string;
}

function loadSavedRoomSession(): StoredRoomSession | null {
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

function saveRoomSession(session: StoredRoomSession): void {
  try {
    window.localStorage.setItem(MP_SESSION_STORAGE_KEY, JSON.stringify(session));
  } catch {
    // Ignore storage quota/privacy restrictions
  }
}

function clearRoomSession(): void {
  try {
    window.localStorage.removeItem(MP_SESSION_STORAGE_KEY);
  } catch {
    // Ignore storage access errors
  }
}

function loadSavedBankroll(): number {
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

function pickDefaultBet(bankroll: number): number {
  const effective = bankroll > 0 ? bankroll : DEFAULT_BANKROLL;
  if (effective >= 50) return 50;
  const fitting = [...BET_PRESETS].reverse().find((preset) => preset <= effective);
  return fitting ?? Math.max(1, Math.floor(effective));
}

function saveBankrollToStorage(amount: number): void {
  try {
    if (Number.isFinite(amount) && amount >= 0) {
      window.localStorage.setItem(MP_BANKROLL_STORAGE_KEY, String(Math.round(amount * 100) / 100));
    }
  } catch {
    // Ignore storage unavailability
  }
}

function outcomeToneClass(outcome: HandOutcome | string): string {
  switch (outcome) {
    case 'natural_blackjack':
      return 'text-[#EAD07A]';
    case 'win':
      return 'text-emerald-300';
    case 'push':
      return 'text-slate-200';
    case 'bust':
    case 'loss':
      return 'text-rose-300';
    default:
      return 'text-slate-200';
  }
}

function canDoubleHand(hand: PublicHandView, allowDas: boolean): boolean {
  if (hand.cards.length !== 2 || hand.is_stood || hand.is_doubled || hand.is_split_aces) {
    return false;
  }
  if (hand.total !== null && (hand.total >= 21 || hand.is_bust)) {
    return false;
  }
  if (hand.is_split_hand && !allowDas) {
    return false;
  }
  return true;
}

function canSplitHand(hand: PublicHandView, splitByValue: boolean): boolean {
  if (
    hand.cards.length !== 2 ||
    hand.is_split_hand ||
    hand.is_stood ||
    hand.is_doubled ||
    hand.is_split_aces
  ) {
    return false;
  }
  const [c1, c2] = hand.cards;
  if (c1.hidden || c2.hidden || !c1.rank || !c2.rank) {
    return false;
  }
  if (splitByValue) {
    const val = (r: string): number => {
      if (r === 'A') return 11;
      if (['10', 'J', 'Q', 'K'].includes(r)) return 10;
      return Number(r);
    };
    return val(c1.rank) === val(c2.rank);
  }
  return c1.rank === c2.rank;
}

function AvatarPickerGrid({
  selectedId,
  autoName,
  role,
  onSelect,
  locale,
  hintText,
  compact = false,
}: {
  selectedId: AvatarId;
  autoName: string;
  role: RoomRole;
  onSelect: (id: AvatarId) => void;
  locale: 'zh-TW' | 'en';
  hintText?: string;
  compact?: boolean;
}) {
  return (
    <div>
      <div className={compact ? 'grid grid-cols-3 gap-2 sm:grid-cols-6' : 'grid grid-cols-3 gap-2 sm:grid-cols-6'}>
        {AVATAR_OPTIONS.map((option) => {
          const isSelected = option.id === selectedId;
          const label = getAvatarLabel(option, locale);
          return (
            <button
              key={option.id}
              type="button"
              onClick={() => onSelect(option.id)}
              aria-pressed={isSelected}
              title={label}
              className={`group flex min-h-[56px] flex-col items-center justify-center gap-1 rounded-xl border p-1.5 transition-all ${
                isSelected
                  ? compact
                    ? 'border-emerald-600 bg-emerald-50 ring-2 ring-emerald-500/30 dark:border-amber-400 dark:bg-amber-950/30 dark:ring-amber-400/30'
                    : 'border-emerald-700 bg-emerald-50 ring-2 ring-emerald-600/30 dark:border-amber-400 dark:bg-amber-950/30 dark:ring-amber-400/30'
                  : 'border-[#DDD5C4] bg-slate-50/70 hover:border-slate-300 hover:bg-slate-100 dark:border-[#264236] dark:bg-slate-800/60 dark:hover:border-slate-600 dark:hover:bg-slate-800'
              }`}
            >
              <PlayerAvatar
                avatarId={option.id}
                name={autoName || label}
                role={role}
                size="sm"
                isActive={false}
                locale={locale}
              />
              <span
                className={`max-w-full truncate text-[10px] font-semibold leading-tight ${
                  isSelected
                    ? 'text-emerald-900 dark:text-amber-300'
                    : 'text-slate-600 dark:text-slate-300'
                }`}
              >
                {label}
              </span>
            </button>
          );
        })}
      </div>
      {hintText && (
        <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
          {hintText}
        </p>
      )}
    </div>
  );
}

export function MultiplayerRoomView({
  isActive = true,
  onSessionChange,
}: {
  isActive?: boolean;
  onSessionChange?: (inRoom: boolean) => void;
}) {
  const { locale, t } = usePreferences();
  const prefersReducedMotion = useReducedMotion();

  // Player bankroll persisted across browser reloads in localStorage
  const [savedBankroll, setSavedBankroll] = useState<number>(() => loadSavedBankroll());

  // Lobby form state
  const [createName, setCreateName] = useState<string>('');
  const [createRole, setCreateRole] = useState<RoomRole>('player');
  const [createAvatarChoice, setCreateAvatarChoice] = useState<AvatarId | null>(null);
  const [createBet, setCreateBet] = useState<number>(() => pickDefaultBet(loadSavedBankroll()));
  const [createDecks, setCreateDecks] = useState<number>(6);
  const [createSoft17, setCreateSoft17] = useState<boolean>(true);
  const [createDealMode, setCreateDealMode] = useState<DealMode>('face_up');

  const [joinCode, setJoinCode] = useState<string>('');
  const [joinName, setJoinName] = useState<string>('');
  const [joinAvatarChoice, setJoinAvatarChoice] = useState<AvatarId | null>(null);
  const [joinBet, setJoinBet] = useState<number>(() => pickDefaultBet(loadSavedBankroll()));
  const [showAvatarPicker, setShowAvatarPicker] = useState<boolean>(false);
  const [mobileRoomMenuOpen, setMobileRoomMenuOpen] = useState<boolean>(false);

  const [submitting, setSubmitting] = useState<'create' | 'join' | null>(null);
  const [lobbyError, setLobbyError] = useState<string | null>(null);

  // Active room session persisted until the user explicitly clicks Leave (or room expires)
  const [sessionCreds, setSessionCreds] = useState<StoredRoomSession | null>(() =>
    loadSavedRoomSession(),
  );

  useEffect(() => {
    onSessionChange?.(Boolean(sessionCreds));
  }, [onSessionChange, sessionCreds]);
  const [room, setRoom] = useState<RoomSnapshot | null>(null);
  const [wsStatus, setWsStatus] = useState<WsConnectionStatus>('idle');
  const [reconnectAttempt, setReconnectAttempt] = useState<number>(0);
  const [reconnectNonce, setReconnectNonce] = useState<number>(0);
  const [tableError, setTableError] = useState<string | null>(null);
  const [copiedCode, setCopiedCode] = useState<boolean>(false);
  const [muted, setMuted] = useState<boolean>(false);
  const [actionPending, setActionPending] = useState<boolean>(false);
  const [drawPulseNonce, setDrawPulseNonce] = useState<number>(0);
  const [flyingCards, setFlyingCards] = useState<FlyingDrawnCard[]>([]);
  const [suppressShoePulse, setSuppressShoePulse] = useState<boolean>(false);

  const wsRef = useRef<WebSocket | null>(null);
  const tableRef = useRef<HTMLElement | null>(null);
  const shoeAnchorRef = useRef<HTMLDivElement | null>(null);
  const flightTimersRef = useRef<number[]>([]);
  const prevMyHandsRef = useRef<{ roundNumber: number; handCounts: number[] } | null>(null);
  const myDrawSeqRef = useRef<number>(0);
  const intentionalCloseRef = useRef<boolean>(false);
  const reconnectTimerRef = useRef<number | null>(null);
  const heartbeatTimerRef = useRef<number | null>(null);
  const prevPhaseRef = useRef<string | null>(null);
  const prevDeckRemainingRef = useRef<number | null>(null);
  const mutedRef = useRef<boolean>(muted);
  const wsDroppedMessageRef = useRef<string>(t.multiplayer.errors.wsDropped);

  useEffect(() => {
    mutedRef.current = muted;
  }, [muted]);

  useEffect(() => {
    wsDroppedMessageRef.current = t.multiplayer.errors.wsDropped;
  }, [t.multiplayer.errors.wsDropped]);

  const clearTimers = useCallback(() => {
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (heartbeatTimerRef.current !== null) {
      window.clearInterval(heartbeatTimerRef.current);
      heartbeatTimerRef.current = null;
    }
  }, []);

  // Trigger smooth deck-stack card draw animation whenever cards leave the shoe
  useEffect(() => {
    if (!room) {
      prevDeckRemainingRef.current = null;
      return;
    }
    const prev = prevDeckRemainingRef.current;
    prevDeckRemainingRef.current = room.deck_remaining;
    if (prev !== null && room.deck_remaining < prev) {
      setDrawPulseNonce((n) => n + 1);
    }
  }, [room]);

  // Cleanup any in-flight card animation timers on unmount
  useEffect(() => {
    return () => {
      flightTimersRef.current.forEach((id) => window.clearTimeout(id));
      flightTimersRef.current = [];
    };
  }, []);

  // Launch a 180-degree flipping card flight from the shoe mouth directly into my newly drawn hand slot
  useLayoutEffect(() => {
    const viewerId = sessionCreds?.playerId ?? null;
    if (!room || !room.game_state || !viewerId) {
      prevMyHandsRef.current =
        room && viewerId ? { roundNumber: room.round_number, handCounts: [] } : null;
      return;
    }

    const myView = room.game_state.players.find((p) => p.player_id === viewerId) ?? null;
    if (!myView || myView.hands.length === 0) {
      prevMyHandsRef.current = { roundNumber: room.round_number, handCounts: [] };
      return;
    }

    const nextCounts = myView.hands.map((h) => h.cards.length);
    const prevSnap = prevMyHandsRef.current;
    prevMyHandsRef.current = { roundNumber: room.round_number, handCounts: nextCounts };

    // Do not animate cards that were already on the table when joining or while tab is hidden
    if (!prevSnap || prefersReducedMotion || !isActive) {
      return;
    }

    const isSameRound = prevSnap.roundNumber === room.round_number;
    const isNewRound = room.round_number > prevSnap.roundNumber;
    if (!isSameRound && !isNewRound) {
      return;
    }

    const newlyDrawn: Array<{
      handIdx: number;
      cardIdx: number;
      totalCards: number;
      card: CardView;
    }> = [];

    myView.hands.forEach((hand, handIdx) => {
      const prevLen = isSameRound ? (prevSnap.handCounts[handIdx] ?? 0) : 0;
      if (hand.cards.length > prevLen) {
        const isNewSplitHand = isSameRound && handIdx >= prevSnap.handCounts.length;
        // On a split, index 0 moved from the original hand rather than being drawn from the shoe
        const startIdx = isNewSplitHand ? Math.max(1, prevLen) : prevLen;
        for (let cIdx = startIdx; cIdx < hand.cards.length; cIdx += 1) {
          newlyDrawn.push({
            handIdx,
            cardIdx: cIdx,
            totalCards: hand.cards.length,
            card: hand.cards[cIdx],
          });
        }
      }
    });

    if (newlyDrawn.length === 0) {
      return;
    }

    const tableEl = tableRef.current;
    const shoeEl = shoeAnchorRef.current;
    if (!tableEl || !shoeEl) {
      return;
    }

    const tableRect = tableEl.getBoundingClientRect();
    const shoeRect = shoeEl.getBoundingClientRect();
    const startX = shoeRect.left + shoeRect.width / 2 - tableRect.left;
    const startY = shoeRect.top + shoeRect.height / 2 - tableRect.top;

    const batch: FlyingDrawnCard[] = [];
    newlyDrawn.forEach((item, orderIdx) => {
      const slotKey = `${viewerId}-${room.round_number}-${item.handIdx}-${item.cardIdx}`;
      const targetEl = tableEl.querySelector(`[data-card-slot="${CSS.escape(slotKey)}"]`);
      if (!(targetEl instanceof HTMLElement)) {
        return;
      }
      const targetRect = targetEl.getBoundingClientRect();
      const cardWidth = targetEl.offsetWidth || 80;
      const cardHeight = targetEl.offsetHeight || 112;
      const endX = targetRect.left + targetRect.width / 2 - tableRect.left;
      const endY = targetRect.top + targetRect.height / 2 - tableRect.top;
      const endRotate =
        item.totalCards > 1 ? (item.cardIdx - (item.totalCards - 1) / 2) * 2.1 : 0;

      myDrawSeqRef.current += 1;
      batch.push({
        id: `fly-${myDrawSeqRef.current}-${slotKey}`,
        slotKey,
        card: item.card,
        startX,
        startY,
        endX,
        endY,
        width: cardWidth,
        height: cardHeight,
        endRotate,
        delay: orderIdx * 0.12,
      });
    });

    if (batch.length === 0) {
      return;
    }

    setSuppressShoePulse(true);
    setFlyingCards((prev) => [...prev, ...batch]);

    const batchIds = new Set(batch.map((b) => b.id));
    const maxFinishMs = Math.round((0.68 + (batch.length - 1) * 0.12) * 1000) + 120;
    const cleanupTimer = window.setTimeout(() => {
      setFlyingCards((prev) => prev.filter((c) => !batchIds.has(c.id)));
      setSuppressShoePulse(false);
    }, maxFinishMs);
    flightTimersRef.current.push(cleanupTimer);
  }, [isActive, prefersReducedMotion, room, sessionCreds?.playerId]);

  const clearInvalidSession = useCallback(() => {
    clearRoomSession();
    intentionalCloseRef.current = true;
    clearTimers();
    if (wsRef.current) {
      wsRef.current.close(1000);
      wsRef.current = null;
    }
    setSessionCreds(null);
    setRoom(null);
    setWsStatus('idle');
    setTableError(null);
    setShowAvatarPicker(false);
    setFlyingCards([]);
    setSuppressShoePulse(false);
    flightTimersRef.current.forEach((id) => window.clearTimeout(id));
    flightTimersRef.current = [];
    prevMyHandsRef.current = null;
    prevPhaseRef.current = null;
    prevDeckRemainingRef.current = null;
  }, [clearTimers]);

  // Restore the room snapshot immediately when resuming a persisted session without a room yet
  useEffect(() => {
    if (!sessionCreds || room) return;
    let cancelled = false;
    fetchMultiplayerRoom(sessionCreds.roomCode, sessionCreds.playerToken)
      .then((snapshot) => {
        if (cancelled) return;
        prevPhaseRef.current = snapshot.game_state?.phase ?? null;
        prevDeckRemainingRef.current = snapshot.deck_remaining;
        setRoom(snapshot);
        setTableError(null);
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof ApiError && (err.status === 401 || err.status === 403 || err.status === 404)) {
          clearInvalidSession();
        } else {
          setTableError(err instanceof Error ? err.message : t.multiplayer.errors.wsDropped);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [clearInvalidSession, room, sessionCreds, t.multiplayer.errors.wsDropped]);

  // Connect & maintain WebSocket lifecycle when sessionCreds is present
  useEffect(() => {
    if (!sessionCreds) {
      clearTimers();
      if (wsRef.current) {
        intentionalCloseRef.current = true;
        wsRef.current.close();
        wsRef.current = null;
      }
      setWsStatus('idle');
      return;
    }

    intentionalCloseRef.current = false;
    let activeSocket = true;
    let retryCount = 0;

    const connectSocket = (isRetry: boolean) => {
      if (!activeSocket || intentionalCloseRef.current) return;
      clearTimers();

      setWsStatus(isRetry ? 'reconnecting' : 'connecting');
      const wsPath = `/api/rooms/${encodeURIComponent(sessionCreds.roomCode)}/ws?token=${encodeURIComponent(
        sessionCreds.playerToken,
      )}`;
      const ws = new WebSocket(buildWsUrl(wsPath));
      wsRef.current = ws;

      ws.onopen = () => {
        if (!activeSocket || wsRef.current !== ws) return;
        retryCount = 0;
        setReconnectAttempt(0);
        setWsStatus('connected');
        setTableError(null);

        heartbeatTimerRef.current = window.setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'ping' }));
          }
        }, 25000);
      };

      ws.onmessage = (event) => {
        if (!activeSocket) return;
        try {
          const msg = JSON.parse(String(event.data)) as RoomWsServerMessage;
          if (msg.type === 'room_state') {
            const nextPhase = msg.room.game_state?.phase ?? null;
            const prevPhase = prevPhaseRef.current;
            prevPhaseRef.current = nextPhase;

            setRoom(msg.room);
            setActionPending(false);
            setTableError(null);

            if (msg.event === 'round_settled' || (msg.event === 'action_performed' && nextPhase === 'settled')) {
              if (prevPhase !== 'settled') {
                playTone('win', mutedRef.current);
              }
            } else if (
              msg.event === 'round_started' ||
              msg.event === 'action_performed' ||
              msg.event === 'dealer_step'
            ) {
              playTone('deal', mutedRef.current);
            }
          } else if (msg.type === 'error') {
            setActionPending(false);
            setTableError(msg.message);
            if (msg.code === 'unauthorized' || msg.code === 'room_not_found') {
              clearInvalidSession();
            }
          }
        } catch {
          // Ignore malformed frame
        }
      };

      ws.onerror = () => {
        if (!activeSocket) return;
        setActionPending(false);
      };

      ws.onclose = (ev) => {
        if (!activeSocket || wsRef.current !== ws) return;
        wsRef.current = null;
        clearTimers();
        setActionPending(false);

        if (ev.code === 4401 || ev.code === 4404) {
          clearInvalidSession();
          return;
        }

        if (intentionalCloseRef.current || ev.code === 1000 || ev.code === 4409) {
          setWsStatus('disconnected');
          return;
        }

        if (retryCount < MAX_RECONNECT_ATTEMPTS) {
          retryCount += 1;
          setReconnectAttempt(retryCount);
          setWsStatus('reconnecting');
          setTableError(wsDroppedMessageRef.current);
          const delayMs = Math.min(8000, 900 * Math.pow(1.6, retryCount - 1));
          reconnectTimerRef.current = window.setTimeout(() => {
            connectSocket(true);
          }, delayMs);
        } else {
          setWsStatus('disconnected');
          setTableError(wsDroppedMessageRef.current);
        }
      };
    };

    connectSocket(reconnectNonce > 0);

    return () => {
      activeSocket = false;
      clearTimers();
      if (wsRef.current) {
        intentionalCloseRef.current = true;
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [clearInvalidSession, clearTimers, reconnectNonce, sessionCreds]);

  const sendWsMessage = useCallback((payload: Record<string, unknown>): boolean => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    ws.send(JSON.stringify(payload));
    return true;
  }, []);

  const myPlayerId = sessionCreds?.playerId ?? room?.my_player_id ?? null;
  const mySeatMeta = room?.players.find((p) => p.player_id === myPlayerId) ?? null;

  // Sync player bankroll from server snapshot back to localStorage
  useEffect(() => {
    if (!mySeatMeta || mySeatMeta.role !== 'player') return;
    setSavedBankroll(mySeatMeta.bankroll);
    saveBankrollToStorage(mySeatMeta.bankroll);
  }, [mySeatMeta]);

  const handleResetSavedLobbyBankroll = () => {
    setSavedBankroll(DEFAULT_BANKROLL);
    saveBankrollToStorage(DEFAULT_BANKROLL);
    setCreateBet(50);
    setJoinBet(50);
  };

  const effectiveCreateAvatarId: AvatarId =
    createAvatarChoice ??
    loadAvatarForName(createName) ??
    getDefaultAvatarForName(createName, createRole);

  const effectiveJoinAvatarId: AvatarId =
    joinAvatarChoice ??
    loadAvatarForName(joinName) ??
    getDefaultAvatarForName(joinName, 'player');

  const handleCreateNameChange = (value: string) => {
    setCreateName(value);
    const saved = loadAvatarForName(value);
    if (saved) {
      setCreateAvatarChoice(saved);
    } else if (createAvatarChoice === null) {
      // Keep deterministic auto-assignment tied to name
      setCreateAvatarChoice(null);
    }
  };

  const handleJoinNameChange = (value: string) => {
    setJoinName(value);
    const saved = loadAvatarForName(value);
    if (saved) {
      setJoinAvatarChoice(saved);
    } else if (joinAvatarChoice === null) {
      setJoinAvatarChoice(null);
    }
  };

  const handleCreateAvatarSelect = (avatarId: AvatarId) => {
    setCreateAvatarChoice(avatarId);
    if (createName.trim()) {
      saveAvatarForName(createName, avatarId);
    }
  };

  const handleJoinAvatarSelect = (avatarId: AvatarId) => {
    setJoinAvatarChoice(avatarId);
    if (joinName.trim()) {
      saveAvatarForName(joinName, avatarId);
    }
  };

  const handleCreateRoom = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = createName.trim();
    if (!cleaned) {
      setLobbyError(t.multiplayer.errors.nameRequired);
      return;
    }
    const startingBankroll = savedBankroll > 0 ? savedBankroll : DEFAULT_BANKROLL;
    if (savedBankroll <= 0) {
      setSavedBankroll(DEFAULT_BANKROLL);
      saveBankrollToStorage(DEFAULT_BANKROLL);
    }
    const safeInitialBet = Math.min(createBet, startingBankroll);
    const chosenAvatar = effectiveCreateAvatarId;
    saveAvatarForName(cleaned, chosenAvatar);

    setSubmitting('create');
    setLobbyError(null);
    try {
      const res = await createMultiplayerRoom({
        player_name: cleaned,
        host_role: createRole,
        avatar_id: chosenAvatar,
        initial_bankroll: startingBankroll,
        initial_bet: safeInitialBet,
        deal_mode: createDealMode,
        num_decks: createDecks,
        stand_on_soft_17: createSoft17,
      });
      prevPhaseRef.current = res.room.game_state?.phase ?? null;
      prevDeckRemainingRef.current = res.room.deck_remaining;
      setRoom(res.room);
      setShowAvatarPicker(false);
      const nextCreds: StoredRoomSession = {
        roomCode: res.room_code,
        playerId: res.player_id,
        playerToken: res.player_token,
      };
      saveRoomSession(nextCreds);
      setSessionCreds(nextCreds);
    } catch (err) {
      setLobbyError(err instanceof Error ? err.message : t.multiplayer.errors.createFailed);
    } finally {
      setSubmitting(null);
    }
  };

  const handleJoinRoom = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanedCode = joinCode.trim().toUpperCase();
    const cleanedName = joinName.trim();
    if (!cleanedCode) {
      setLobbyError(t.multiplayer.errors.codeRequired);
      return;
    }
    if (!cleanedName) {
      setLobbyError(t.multiplayer.errors.nameRequired);
      return;
    }
    const startingBankroll = savedBankroll > 0 ? savedBankroll : DEFAULT_BANKROLL;
    if (savedBankroll <= 0) {
      setSavedBankroll(DEFAULT_BANKROLL);
      saveBankrollToStorage(DEFAULT_BANKROLL);
    }
    const safeInitialBet = Math.min(joinBet, startingBankroll);
    const chosenAvatar = effectiveJoinAvatarId;
    saveAvatarForName(cleanedName, chosenAvatar);

    setSubmitting('join');
    setLobbyError(null);
    try {
      const res = await joinMultiplayerRoom(cleanedCode, {
        player_name: cleanedName,
        avatar_id: chosenAvatar,
        initial_bankroll: startingBankroll,
        initial_bet: safeInitialBet,
      });
      prevPhaseRef.current = res.room.game_state?.phase ?? null;
      prevDeckRemainingRef.current = res.room.deck_remaining;
      setRoom(res.room);
      setShowAvatarPicker(false);
      const nextCreds: StoredRoomSession = {
        roomCode: res.room_code,
        playerId: res.player_id,
        playerToken: res.player_token,
      };
      saveRoomSession(nextCreds);
      setSessionCreds(nextCreds);
    } catch (err) {
      setLobbyError(err instanceof Error ? err.message : t.multiplayer.errors.joinFailed);
    } finally {
      setSubmitting(null);
    }
  };

  const handleCopyCode = async () => {
    if (!room) return;
    try {
      await navigator.clipboard.writeText(room.room_code);
      setCopiedCode(true);
      window.setTimeout(() => setCopiedCode(false), 1800);
    } catch {
      // Clipboard not permitted
    }
  };

  const handleManualReconnect = () => {
    setTableError(null);
    setReconnectAttempt(0);
    setReconnectNonce((n) => n + 1);
  };

  const handleManualSync = async () => {
    if (!sessionCreds) return;
    if (!sendWsMessage({ type: 'sync' })) {
      try {
        const snapshot = await fetchMultiplayerRoom(sessionCreds.roomCode, sessionCreds.playerToken);
        setRoom(snapshot);
        setTableError(null);
      } catch (err) {
        setTableError(err instanceof Error ? err.message : t.multiplayer.errors.wsDropped);
      }
    }
  };

  const isRoundBusy =
    room?.room_status === 'in_round' || room?.room_status === 'dealer_thinking';

  const handleLeaveRoom = () => {
    if (isRoundBusy) {
      setTableError(t.multiplayer.errors.cannotLeaveMidRound);
      return;
    }
    intentionalCloseRef.current = true;
    sendWsMessage({ type: 'leave_room' });
    clearRoomSession();
    clearTimers();
    if (wsRef.current) {
      wsRef.current.close(1000);
      wsRef.current = null;
    }
    setSessionCreds(null);
    setRoom(null);
    setTableError(null);
    setShowAvatarPicker(false);
    setFlyingCards([]);
    setSuppressShoePulse(false);
    flightTimersRef.current.forEach((id) => window.clearTimeout(id));
    flightTimersRef.current = [];
    prevMyHandsRef.current = null;
    setCreateBet((prev) => (prev > savedBankroll ? pickDefaultBet(savedBankroll) : prev));
    setJoinBet((prev) => (prev > savedBankroll ? pickDefaultBet(savedBankroll) : prev));
    prevPhaseRef.current = null;
    prevDeckRemainingRef.current = null;
  };

  const handleStartRound = () => {
    if (actionPending) return;
    setActionPending(true);
    setTableError(null);
    if (!sendWsMessage({ type: room?.round_number === 0 ? 'start_game' : 'start_round' })) {
      setActionPending(false);
      setTableError(t.multiplayer.errors.wsDropped);
    }
  };

  const handleResetShoe = () => {
    if (actionPending) return;
    setActionPending(true);
    setTableError(null);
    if (!sendWsMessage({ type: 'reset_shoe' })) {
      setActionPending(false);
      setTableError(t.multiplayer.errors.wsDropped);
    }
  };

  const handleChangeBet = (bet: number) => {
    if (isRoundBusy) return;
    setTableError(null);
    if (!sendWsMessage({ type: 'set_bet', bet })) {
      setTableError(t.multiplayer.errors.wsDropped);
    }
  };

  const handleReplenishBankroll = () => {
    if (isRoundBusy || mySeatMeta?.role !== 'player') return;
    setTableError(null);
    if (!sendWsMessage({ type: 'reset_bankroll', amount: DEFAULT_BANKROLL })) {
      setTableError(t.multiplayer.errors.wsDropped);
    }
  };

  const handleUpdateLiveAvatar = (avatarId: AvatarId) => {
    if (!mySeatMeta) return;
    saveAvatarForName(mySeatMeta.player_name, avatarId);
    setTableError(null);
    if (!sendWsMessage({ type: 'set_avatar', avatar_id: avatarId })) {
      setTableError(t.multiplayer.errors.wsDropped);
      return;
    }
    setShowAvatarPicker(false);
  };

  const handleAction = useCallback(
    (action: PlayerAction) => {
      if (actionPending) return;
      setActionPending(true);
      setTableError(null);
      if (!sendWsMessage({ type: 'player_action', action })) {
        setActionPending(false);
        setTableError(t.multiplayer.errors.wsDropped);
      }
    },
    [actionPending, sendWsMessage, t.multiplayer.errors.wsDropped],
  );

  const isHost = Boolean(myPlayerId && room && room.host_player_id === myPlayerId);
  const hostMeta = room?.players.find((p) => p.player_id === room.host_player_id) ?? null;
  const bettingSeats = room ? room.players.filter((p) => p.role === 'player') : [];
  const dealerHostSeat = room ? room.players.find((p) => p.role === 'dealer') ?? null : null;
  const isDealerHost = mySeatMeta?.role === 'dealer';

  const gameState = room?.game_state ?? null;
  const activePlayerId = gameState?.active_player_id ?? null;
  const activeHandIdx = gameState?.active_hand_index ?? null;
  const activeSeatMeta = room?.players.find((p) => p.player_id === activePlayerId) ?? null;

  const isMyTurn = Boolean(
    gameState &&
      gameState.phase === 'player_turn' &&
      mySeatMeta?.role === 'player' &&
      myPlayerId &&
      activePlayerId === myPlayerId &&
      wsStatus === 'connected',
  );

  const myActiveHand: PublicHandView | null =
    isMyTurn && gameState && activeHandIdx !== null
      ? gameState.players.find((p) => p.player_id === myPlayerId)?.hands[activeHandIdx] ?? null
      : null;

  const myCurrentBankroll = mySeatMeta?.role === 'player' ? mySeatMeta.bankroll : 0;

  const canDouble =
    isMyTurn &&
    myActiveHand !== null &&
    myCurrentBankroll >= myActiveHand.bet &&
    canDoubleHand(myActiveHand, room?.config.allow_double_after_split ?? true);
  const canSplit =
    isMyTurn &&
    myActiveHand !== null &&
    myCurrentBankroll >= myActiveHand.bet &&
    canSplitHand(myActiveHand, room?.config.split_by_value ?? true);

  // Keyboard shortcuts strictly when multiplayer view is active and it's your player turn
  useEffect(() => {
    if (!isActive || !room) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) {
        return;
      }
      if (!isMyTurn || actionPending) return;
      const key = event.key.toLowerCase();
      if (key === 'h') void handleAction('hit');
      else if (key === 's') void handleAction('stand');
      else if (key === 'd' && canDouble) void handleAction('double_down');
      else if (key === 'p' && canSplit) void handleAction('split');
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [actionPending, canDouble, canSplit, handleAction, isActive, isMyTurn, room]);

  // Resuming persisted room session after reload / revisit
  if (sessionCreds && !room) {
    return (
      <div className="rounded-2xl border border-[#DDD5C4] bg-[#FBF9F4] p-8 text-center shadow-sm dark:border-[#1E352B] dark:bg-[#101F19]">
        <RefreshCw
          className="mx-auto mb-3 h-6 w-6 animate-spin text-emerald-700 dark:text-emerald-400"
          aria-hidden="true"
        />
        <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
          {t.multiplayer.resumingSession}
        </p>
        <p className="mt-1 font-mono text-xs text-slate-500 dark:text-slate-400">
          {sessionCreds.roomCode}
        </p>
        {tableError && (
          <p className="mt-3 text-xs font-medium text-rose-700 dark:text-rose-300">{tableError}</p>
        )}
        <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
          <button
            type="button"
            onClick={handleManualReconnect}
            className="min-h-[40px] rounded-lg bg-[#0B3D2E] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#082E22] dark:bg-[#135A44] dark:hover:bg-[#186E53]"
          >
            {t.multiplayer.reconnectBtn}
          </button>
          <button
            type="button"
            onClick={clearInvalidSession}
            className="min-h-[40px] rounded-lg border border-[#DDD5C4] bg-[#FBF9F4] px-4 py-2 text-xs font-semibold text-slate-700 transition-colors hover:bg-slate-50 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-200 dark:hover:bg-slate-700"
          >
            {t.multiplayer.backToLobbyBtn}
          </button>
        </div>
      </div>
    );
  }

  // Lobby Screen
  if (!room || !sessionCreds) {
    return (
      <div className="space-y-6">
        <div className="rounded-2xl border border-[#DDD5C4] bg-[#FBF9F4] p-5 shadow-sm dark:border-[#1E352B] dark:bg-[#101F19] sm:p-6">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#0B3D2E] text-[#EAD07A] dark:bg-emerald-800">
                <Users className="h-5 w-5" aria-hidden="true" />
              </div>
              <div>
                <h1 className="font-display text-lg font-bold text-slate-900 dark:text-slate-50 sm:text-xl">
                  {t.multiplayer.lobbyTitle}
                </h1>
                <p className="mt-1 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                  {t.multiplayer.lobbySubtitle}
                </p>
              </div>
            </div>

            {/* Persisted Player Bankroll Summary in Lobby */}
            <div className="flex flex-wrap items-center gap-3 rounded-xl border border-emerald-200 bg-emerald-50/80 px-4 py-2.5 dark:border-emerald-800/70 dark:bg-emerald-950/40">
              <Coins className="h-4 w-4 text-amber-600 dark:text-amber-400" aria-hidden="true" />
              <div>
                <p className="text-[11px] font-medium text-slate-600 dark:text-slate-300">
                  {t.multiplayer.initialBankrollLabel}
                </p>
                <p className="font-mono text-base font-bold tabular-nums text-emerald-900 dark:text-emerald-200">
                  ${savedBankroll.toLocaleString(undefined, { maximumFractionDigits: 0 })}
                </p>
              </div>
              {savedBankroll !== DEFAULT_BANKROLL && (
                <button
                  type="button"
                  onClick={handleResetSavedLobbyBankroll}
                  className="ml-1 rounded-lg border border-emerald-300 bg-[#FBF9F4] px-2.5 py-1 text-xs font-semibold text-emerald-800 transition-colors hover:bg-emerald-100 dark:border-emerald-700 dark:bg-[#0B1612] dark:text-emerald-200 dark:hover:bg-slate-800"
                >
                  {t.multiplayer.resetSavedBankrollBtn}
                </button>
              )}
            </div>
          </div>

          {lobbyError && (
            <div
              role="alert"
              className="mt-4 rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-sm font-medium text-rose-800 dark:border-rose-800/70 dark:bg-rose-950/50 dark:text-rose-200"
            >
              {lobbyError}
            </div>
          )}
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          {/* Create Room Form */}
          <form
            onSubmit={handleCreateRoom}
            className="flex flex-col justify-between rounded-2xl border border-[#DDD5C4] bg-[#FBF9F4] p-5 shadow-sm dark:border-[#1E352B] dark:bg-[#101F19] sm:p-6"
          >
            <div className="space-y-4">
              <div>
                <h2 className="font-display text-base font-bold text-slate-900 dark:text-slate-50">
                  {t.multiplayer.createTitle}
                </h2>
                <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                  {t.multiplayer.createSubtitle}
                </p>
              </div>

              {/* Room Role Selector (Player vs Dealer) */}
              <div>
                <span className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.multiplayer.roleSelectLabel}
                </span>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => setCreateRole('player')}
                    className={`flex min-h-[42px] items-center justify-center gap-2 rounded-xl border px-3 py-2 text-xs font-bold transition-colors ${
                      createRole === 'player'
                        ? 'border-emerald-700 bg-[#0B3D2E] text-white dark:border-emerald-500 dark:bg-[#135A44]'
                        : 'border-[#DDD5C4] bg-[#F3EFE6] text-slate-700 hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-300 dark:hover:bg-slate-700'
                    }`}
                  >
                    <Users className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{t.multiplayer.rolePlayerBtn}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setCreateRole('dealer')}
                    className={`flex min-h-[42px] items-center justify-center gap-2 rounded-xl border px-3 py-2 text-xs font-bold transition-colors ${
                      createRole === 'dealer'
                        ? 'border-amber-600 bg-amber-600 text-white dark:border-amber-500 dark:bg-amber-600'
                        : 'border-[#DDD5C4] bg-[#F3EFE6] text-slate-700 hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-300 dark:hover:bg-slate-700'
                    }`}
                  >
                    <Crown className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{t.multiplayer.roleDealerBtn}</span>
                  </button>
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                  {createRole === 'dealer' ? t.multiplayer.roleDealerHint : t.multiplayer.rolePlayerHint}
                </p>
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.multiplayer.playerNameLabel}
                </label>
                <input
                  type="text"
                  maxLength={32}
                  value={createName}
                  onChange={(e) => handleCreateNameChange(e.target.value)}
                  placeholder={t.multiplayer.playerNamePlaceholder}
                  className="w-full rounded-xl border border-slate-300 bg-[#FBF9F4] px-3.5 py-2.5 text-sm text-slate-900 outline-none transition-colors focus:border-emerald-600 focus:ring-2 focus:ring-emerald-600/20 dark:border-[#264236] dark:bg-[#0B1612] dark:text-slate-100"
                />
              </div>

              <div>
                <span className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.multiplayer.avatar.selectLabel}
                </span>
                <AvatarPickerGrid
                  selectedId={effectiveCreateAvatarId}
                  autoName={createName}
                  role={createRole}
                  onSelect={handleCreateAvatarSelect}
                  locale={locale}
                  hintText={
                    createAvatarChoice
                      ? t.multiplayer.avatar.boundToNameHint
                      : t.multiplayer.avatar.autoAssignedHint(
                          getAvatarLabel(
                            resolveAvatar(effectiveCreateAvatarId, createName, createRole),
                            locale,
                          ),
                        )
                  }
                />
              </div>

              {createRole === 'player' && (
                <div>
                  <span className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    {t.multiplayer.initialBetLabel}
                  </span>
                  <div className="flex flex-wrap gap-2">
                    {BET_PRESETS.map((amt) => {
                      const exceedsBankroll = amt > savedBankroll;
                      return (
                        <button
                          key={amt}
                          type="button"
                          disabled={exceedsBankroll}
                          onClick={() => setCreateBet(amt)}
                          className={`rounded-lg border px-3 py-1.5 font-mono text-xs font-semibold tabular-nums transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                            createBet === amt
                              ? 'border-emerald-700 bg-[#0B3D2E] text-white dark:border-emerald-500 dark:bg-[#135A44]'
                              : 'border-[#DDD5C4] bg-[#F3EFE6] text-slate-700 hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-300 dark:hover:bg-slate-700'
                          }`}
                        >
                          ${amt}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="grid gap-4 sm:grid-cols-3">
                <div>
                  <span className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    {t.multiplayer.decksLabel}
                  </span>
                  <div className="flex gap-1.5">
                    {[1, 2, 6].map((d) => (
                      <button
                        key={d}
                        type="button"
                        onClick={() => setCreateDecks(d)}
                        className={`flex-1 rounded-lg border py-1.5 text-xs font-semibold transition-colors ${
                          createDecks === d
                            ? 'border-emerald-700 bg-[#0B3D2E] text-white dark:border-emerald-500 dark:bg-[#135A44]'
                            : 'border-[#DDD5C4] bg-[#F3EFE6] text-slate-700 hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-300'
                        }`}
                      >
                        {d}D
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <span className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    {t.multiplayer.soft17Label}
                  </span>
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      onClick={() => setCreateSoft17(true)}
                      className={`flex-1 rounded-lg border py-1.5 text-xs font-semibold transition-colors ${
                        createSoft17
                          ? 'border-emerald-700 bg-[#0B3D2E] text-white dark:border-emerald-500 dark:bg-[#135A44]'
                          : 'border-[#DDD5C4] bg-[#F3EFE6] text-slate-700 hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-300'
                      }`}
                    >
                      S17
                    </button>
                    <button
                      type="button"
                      onClick={() => setCreateSoft17(false)}
                      className={`flex-1 rounded-lg border py-1.5 text-xs font-semibold transition-colors ${
                        !createSoft17
                          ? 'border-emerald-700 bg-[#0B3D2E] text-white dark:border-emerald-500 dark:bg-[#135A44]'
                          : 'border-[#DDD5C4] bg-[#F3EFE6] text-slate-700 hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-300'
                      }`}
                    >
                      H17
                    </button>
                  </div>
                </div>

                <div>
                  <span className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    {t.multiplayer.visibilityLabel}
                  </span>
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      onClick={() => setCreateDealMode('face_up')}
                      className={`flex-1 rounded-lg border py-1.5 text-xs font-semibold transition-colors ${
                        createDealMode === 'face_up'
                          ? 'border-emerald-700 bg-[#0B3D2E] text-white dark:border-emerald-500 dark:bg-[#135A44]'
                          : 'border-[#DDD5C4] bg-[#F3EFE6] text-slate-700 hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-300'
                      }`}
                    >
                      {t.game.faceUpBtn}
                    </button>
                    <button
                      type="button"
                      onClick={() => setCreateDealMode('face_down')}
                      className={`flex-1 rounded-lg border py-1.5 text-xs font-semibold transition-colors ${
                        createDealMode === 'face_down'
                          ? 'border-emerald-700 bg-[#0B3D2E] text-white dark:border-emerald-500 dark:bg-[#135A44]'
                          : 'border-[#DDD5C4] bg-[#F3EFE6] text-slate-700 hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-300'
                      }`}
                    >
                      {t.game.faceDownBtn}
                    </button>
                  </div>
                </div>
              </div>
            </div>

            <button
              type="submit"
              disabled={submitting !== null}
              className="mt-6 min-h-[44px] w-full rounded-xl bg-[#0B3D2E] px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[#082E22] disabled:opacity-50 dark:bg-[#135A44] dark:hover:bg-[#186E53]"
            >
              {submitting === 'create' ? t.multiplayer.creatingBtn : t.multiplayer.createBtn}
            </button>
          </form>

          {/* Join Room Form */}
          <form
            onSubmit={handleJoinRoom}
            className="flex flex-col justify-between rounded-2xl border border-[#DDD5C4] bg-[#FBF9F4] p-5 shadow-sm dark:border-[#1E352B] dark:bg-[#101F19] sm:p-6"
          >
            <div className="space-y-4">
              <div>
                <h2 className="font-display text-base font-bold text-slate-900 dark:text-slate-50">
                  {t.multiplayer.joinTitle}
                </h2>
                <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                  {t.multiplayer.joinSubtitle}
                </p>
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.multiplayer.roomCodeLabel}
                </label>
                <input
                  type="text"
                  maxLength={10}
                  value={joinCode}
                  onChange={(e) => setJoinCode(e.target.value.toUpperCase())}
                  placeholder={t.multiplayer.roomCodePlaceholder}
                  className="w-full rounded-xl border border-slate-300 bg-[#FBF9F4] px-3.5 py-2.5 font-mono text-sm font-bold tracking-widest uppercase text-slate-900 outline-none transition-colors focus:border-emerald-600 focus:ring-2 focus:ring-emerald-600/20 dark:border-[#264236] dark:bg-[#0B1612] dark:text-slate-100"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.multiplayer.playerNameLabel}
                </label>
                <input
                  type="text"
                  maxLength={32}
                  value={joinName}
                  onChange={(e) => handleJoinNameChange(e.target.value)}
                  placeholder={t.multiplayer.playerNamePlaceholder}
                  className="w-full rounded-xl border border-slate-300 bg-[#FBF9F4] px-3.5 py-2.5 text-sm text-slate-900 outline-none transition-colors focus:border-emerald-600 focus:ring-2 focus:ring-emerald-600/20 dark:border-[#264236] dark:bg-[#0B1612] dark:text-slate-100"
                />
              </div>

              <div>
                <span className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.multiplayer.avatar.selectLabel}
                </span>
                <AvatarPickerGrid
                  selectedId={effectiveJoinAvatarId}
                  autoName={joinName}
                  role="player"
                  onSelect={handleJoinAvatarSelect}
                  locale={locale}
                  hintText={
                    joinAvatarChoice
                      ? t.multiplayer.avatar.boundToNameHint
                      : t.multiplayer.avatar.autoAssignedHint(
                          getAvatarLabel(
                            resolveAvatar(effectiveJoinAvatarId, joinName, 'player'),
                            locale,
                          ),
                        )
                  }
                />
              </div>

              <div>
                <span className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.multiplayer.initialBetLabel}
                </span>
                <div className="flex flex-wrap gap-2">
                  {BET_PRESETS.map((amt) => {
                    const exceedsBankroll = amt > savedBankroll;
                    return (
                      <button
                        key={amt}
                        type="button"
                        disabled={exceedsBankroll}
                        onClick={() => setJoinBet(amt)}
                        className={`rounded-lg border px-3 py-1.5 font-mono text-xs font-semibold tabular-nums transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                          joinBet === amt
                            ? 'border-emerald-700 bg-[#0B3D2E] text-white dark:border-emerald-500 dark:bg-[#135A44]'
                            : 'border-[#DDD5C4] bg-[#F3EFE6] text-slate-700 hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-300 dark:hover:bg-slate-700'
                        }`}
                      >
                        ${amt}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <button
              type="submit"
              disabled={submitting !== null}
              className="mt-6 min-h-[44px] w-full rounded-xl border border-emerald-700 bg-[#FBF9F4] px-4 py-2.5 text-sm font-semibold text-emerald-800 transition-colors hover:bg-emerald-50 disabled:opacity-50 dark:border-emerald-600 dark:bg-[#0B1612] dark:text-emerald-300 dark:hover:bg-emerald-950/40"
            >
              {submitting === 'join' ? t.multiplayer.joiningBtn : t.multiplayer.joinBtn}
            </button>
          </form>
        </div>
      </div>
    );
  }

  // Active Multiplayer Table View
  const roomStatusLabel =
    room.room_status === 'waiting'
      ? t.multiplayer.statusWaiting
      : room.room_status === 'in_round'
        ? t.multiplayer.statusInRound
        : room.room_status === 'dealer_thinking'
          ? t.multiplayer.statusDealerThinking
          : t.multiplayer.statusSettled;

  const wsLabel =
    wsStatus === 'connected'
      ? t.multiplayer.wsConnected
      : wsStatus === 'connecting'
        ? t.multiplayer.wsConnecting
        : wsStatus === 'reconnecting'
          ? t.multiplayer.wsReconnecting(reconnectAttempt)
          : t.multiplayer.wsDisconnected;

  const isDealerThinking = room.room_status === 'dealer_thinking' || room.dealer_thinking;
  const isDealerTurnFocus =
    isDealerThinking || gameState?.phase === 'dealer_turn';
  const hasAnyActiveTurnFocus =
    isDealerTurnFocus || (gameState?.phase === 'player_turn' && Boolean(activePlayerId));
  const playerBankrollLow =
    !isDealerHost &&
    mySeatMeta !== null &&
    (mySeatMeta.bankroll < 10 || mySeatMeta.bankroll < mySeatMeta.bet);

  const mySeat = bettingSeats.find((seat) => seat.player_id === myPlayerId) ?? null;
  const otherSeats = bettingSeats.filter((seat) => seat.player_id !== myPlayerId);

  const renderSeatCard = (seat: (typeof bettingSeats)[number], isOpponentOnMobile = false) => {
    const playerView = gameState?.players.find((p) => p.player_id === seat.player_id) ?? null;
    const isActiveSeat =
      !isDealerTurnFocus &&
      gameState?.phase === 'player_turn' &&
      activePlayerId === seat.player_id;
    const isDimmedSeat = hasAnyActiveTurnFocus && !isActiveSeat;
    const isMe = seat.player_id === myPlayerId;

    return (
      <motion.div
        key={seat.player_id}
        initial={false}
        animate={{
          scale: prefersReducedMotion
            ? 1
            : isActiveSeat
              ? 1.015
              : isDimmedSeat
                ? 0.98
                : 1,
          opacity: isDimmedSeat ? 0.62 : 1,
        }}
        transition={
          prefersReducedMotion
            ? { duration: 0 }
            : { type: 'spring', stiffness: 320, damping: 26, mass: 0.75 }
        }
        className={`rounded-2xl border p-3 transition-colors duration-200 sm:p-4 ${
          isOpponentOnMobile
            ? 'w-[244px] shrink-0 snap-start sm:w-auto sm:shrink'
            : ''
        } ${
          isActiveSeat
            ? 'border-[#D4AF37] bg-black/40 shadow-[0_0_24px_rgba(212,175,55,0.22),0_0_0_2px_rgba(212,175,55,0.45)]'
            : isMe
              ? 'border-[#D4AF37]/50 bg-black/28'
              : 'border-emerald-400/20 bg-black/15'
        }`}
      >
        <div className="mb-2 flex items-center justify-between gap-2 border-b border-[#D4AF37]/15 pb-2 sm:mb-3 sm:gap-2.5 sm:pb-2.5">
          <div className="flex min-w-0 items-center gap-2 sm:gap-2.5">
            <PlayerAvatar
              avatarId={seat.avatar_id}
              name={seat.player_name}
              role="player"
              size="sm"
              isActive={isActiveSeat}
              isDimmed={isDimmedSeat}
              connected={seat.connected}
              showOnlineDot
              locale={locale}
            />
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-1 text-sm font-bold text-white">
                <span className="truncate">{seat.player_name}</span>
                {isMe && (
                  <span className="text-xs font-semibold text-[#EAD07A]">
                    ({t.multiplayer.youTag})
                  </span>
                )}
              </div>
              <p className="mt-0.5 truncate text-[11px] font-medium text-emerald-200/85 tabular-nums">
                {seat.is_host && (
                  <>
                    <span className="text-[#EAD07A]">{t.multiplayer.hostTag}</span>
                    <span aria-hidden="true"> · </span>
                  </>
                )}
                <span className={seat.connected ? 'text-emerald-300' : 'text-rose-300'}>
                  {seat.connected ? t.multiplayer.onlineTag : t.multiplayer.offlineTag}
                </span>
                <span aria-hidden="true"> · </span>
                <span className="text-[#EAD07A]">${seat.bankroll.toFixed(0)}</span>
                <span aria-hidden="true"> · </span>
                <span>
                  {t.multiplayer.betPrefix}${seat.bet.toFixed(0)}
                </span>
                <span className="hidden sm:inline">
                  <span aria-hidden="true"> · </span>
                  <span>
                    {seat.net_profit >= 0
                      ? `+$${seat.net_profit.toFixed(0)}`
                      : `-$${Math.abs(seat.net_profit).toFixed(0)}`}
                  </span>
                </span>
              </p>
            </div>
          </div>

          {isActiveSeat && (
            <span className="shrink-0 font-mono text-[10px] font-bold tracking-wide text-[#EAD07A] uppercase">
              {t.game.activeTurn}
            </span>
          )}
        </div>

        {playerView && playerView.hands.length > 0 ? (
          <div className="space-y-2 sm:space-y-3">
            {playerView.hands.map((hand, handIdx) => {
              const isThisActiveHand = isActiveSeat && activeHandIdx === handIdx;
              return (
                <div
                  key={`${seat.player_id}-hand-${handIdx}`}
                  className={`rounded-xl border p-2 sm:p-2.5 ${
                    isThisActiveHand
                      ? 'border-[#D4AF37]/75 bg-[#06241B]/65'
                      : 'border-white/10 bg-black/15'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-center py-0.5 sm:py-1">
                    {hand.cards.map((card, cIdx) => {
                      const cardSlotKey = `${seat.player_id}-${room.round_number}-${handIdx}-${cIdx}`;
                      const isInFlight =
                        isMe && flyingCards.some((fly) => fly.slotKey === cardSlotKey);
                      return (
                        <PlayingCard
                          key={cardSlotKey}
                          slotKey={isMe ? cardSlotKey : undefined}
                          card={card}
                          index={cIdx}
                          totalCards={hand.cards.length}
                          dealOrder={cIdx}
                          animateDeal={!isMe}
                          hiddenForFlight={isInFlight}
                        />
                      );
                    })}
                  </div>

                  <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-xs tabular-nums sm:mt-2">
                    <span className="font-mono font-semibold text-emerald-100">
                      {hand.total !== null
                        ? t.game.handTotal(hand.total, Boolean(hand.is_soft))
                        : t.game.cardsHidden}
                    </span>
                    <span className="font-mono text-emerald-200/80">
                      ${hand.bet.toFixed(0)}
                      {hand.is_doubled ? ` · ${t.game.doubled}` : ''}
                    </span>
                  </div>

                  {hand.settlement && (
                    <p
                      className={`mt-1 font-mono text-[11px] font-bold tracking-wide tabular-nums sm:mt-1.5 ${outcomeToneClass(
                        hand.settlement.outcome,
                      )}`}
                    >
                      {formatOutcomeLabel(hand.settlement.outcome, locale)}
                      {' · '}
                      {hand.settlement.net_profit >= 0
                        ? `+$${hand.settlement.net_profit.toFixed(0)}`
                        : `-$${Math.abs(hand.settlement.net_profit).toFixed(0)}`}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        ) : (
          <div className="flex h-16 items-center justify-center rounded-xl border border-dashed border-[#D4AF37]/20 text-xs text-emerald-200/65 sm:h-24">
            {t.multiplayer.statusWaiting}
          </div>
        )}
      </motion.div>
    );
  };

  return (
    <div className="space-y-2.5 pb-20 sm:space-y-5 sm:pb-0">
      {/* Room Header & Connection Strip — compact single row on mobile with collapsible menu */}
      <section className="rounded-2xl border border-[#DDD5C4] bg-[#FBF9F4] p-2.5 shadow-sm dark:border-[#1E352B] dark:bg-[#101F19] sm:p-5">
        {/* Mobile Compact Single-Row Bar */}
        <div className="flex items-center justify-between gap-2 sm:hidden">
          <div className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              onClick={handleCopyCode}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1 font-mono text-sm font-bold tracking-widest text-emerald-900 dark:border-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-200"
            >
              <span>{room.room_code}</span>
              {copiedCode ? (
                <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
              ) : (
                <Copy className="h-3 w-3 opacity-70" aria-hidden="true" />
              )}
            </button>

            <span
              className={`inline-flex shrink-0 items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-semibold ${
                wsStatus === 'connected'
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-800/70 dark:bg-emerald-950/50 dark:text-emerald-300'
                  : 'border-[#D4AF37] bg-amber-50 text-amber-800 dark:border-amber-800/70 dark:bg-amber-950/50 dark:text-amber-300'
              }`}
              aria-label={wsLabel}
            >
              {wsStatus === 'connected' ? (
                <Wifi className="h-3 w-3" aria-hidden="true" />
              ) : (
                <WifiOff className="h-3 w-3" aria-hidden="true" />
              )}
              <span className="font-mono tabular-nums">
                {t.multiplayer.roundTag(room.round_number)}
              </span>
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            {wsStatus !== 'connected' && (
              <button
                type="button"
                onClick={handleManualReconnect}
                aria-label={t.multiplayer.reconnectBtn}
                className="inline-flex min-h-[38px] min-w-[38px] items-center justify-center rounded-lg bg-[#D4AF37] text-[#1A1714]"
              >
                <RefreshCw className="h-4 w-4" aria-hidden="true" />
              </button>
            )}
            <button
              type="button"
              onClick={() => setMobileRoomMenuOpen((open) => !open)}
              aria-expanded={mobileRoomMenuOpen}
              className="inline-flex min-h-[38px] items-center gap-1 rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-2.5 py-1 text-xs font-semibold text-[#1A1714] dark:border-[#264236] dark:bg-[#142720] dark:text-[#F3EFE6]"
            >
              <span>{t.multiplayer.mobileRoomControlsBtn}</span>
              {mobileRoomMenuOpen ? (
                <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
          </div>
        </div>

        {/* Full Header Content (always shown on sm+, collapsible on mobile) */}
        <div
          className={`${
            mobileRoomMenuOpen ? 'mt-3 flex border-t border-[#DDD5C4] pt-3 dark:border-[#1E352B]' : 'hidden'
          } flex-wrap items-center justify-between gap-4 sm:mt-0 sm:flex sm:border-t-0 sm:pt-0`}
        >
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-xs font-semibold text-slate-500 dark:text-slate-400">
                {t.multiplayer.roomCodeTag}
              </span>
              <span className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-1 font-mono text-base font-bold tracking-widest text-emerald-900 dark:border-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-200">
                {room.room_code}
              </span>
              <button
                type="button"
                onClick={handleCopyCode}
                className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-2.5 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-200 dark:hover:bg-slate-700"
              >
                {copiedCode ? (
                  <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                ) : (
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                <span>{copiedCode ? t.multiplayer.copiedCodeBtn : t.multiplayer.copyCodeBtn}</span>
              </button>
            </div>

            <p className="text-xs font-medium text-slate-500 dark:text-slate-400 tabular-nums">
              <span>{roomStatusLabel}</span>
              <span aria-hidden="true"> · </span>
              <span>{t.multiplayer.roundTag(room.round_number)}</span>
              <span aria-hidden="true"> · </span>
              <span>{t.multiplayer.playersCount(bettingSeats.length, room.max_players)}</span>
              {dealerHostSeat && (
                <>
                  <span aria-hidden="true"> · </span>
                  <span className="font-semibold text-amber-700 dark:text-amber-300">
                    {t.multiplayer.dealerHostSeatTag(dealerHostSeat.player_name)}
                  </span>
                </>
              )}
              <span aria-hidden="true"> · </span>
              <span>
                {room.config.num_decks === 1
                  ? t.game.deckSingle
                  : t.game.deckMulti(room.config.num_decks)}
              </span>
              <span aria-hidden="true"> · </span>
              <span>{room.config.stand_on_soft_17 ? 'S17' : 'H17'}</span>
              <span aria-hidden="true"> · </span>
              <span>{room.config.deal_mode === 'face_up' ? t.game.faceUpBadge : t.game.faceDownBadge}</span>
              <span aria-hidden="true"> · </span>
              <span>{t.game.cardsLeft(room.deck_remaining)}</span>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold ${
                wsStatus === 'connected'
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-800/70 dark:bg-emerald-950/50 dark:text-emerald-300'
                  : 'border-[#D4AF37] bg-amber-50 text-amber-800 dark:border-amber-800/70 dark:bg-amber-950/50 dark:text-amber-300'
              }`}
            >
              {wsStatus === 'connected' ? (
                <Wifi className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <WifiOff className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>{wsLabel}</span>
            </span>

            {wsStatus !== 'connected' && (
              <button
                type="button"
                onClick={handleManualReconnect}
                className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1 text-xs font-semibold text-white transition-colors hover:bg-amber-700"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{t.multiplayer.reconnectBtn}</span>
              </button>
            )}

            <button
              type="button"
              onClick={handleManualSync}
              className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-[#DDD5C4] bg-[#FBF9F4] px-2.5 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-200 dark:hover:bg-slate-700"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{t.multiplayer.syncBtn}</span>
            </button>

            <button
              type="button"
              onClick={() => setMuted((m) => !m)}
              aria-label={muted ? t.game.unmuteAria : t.game.muteAria}
              className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-[#DDD5C4] bg-[#FBF9F4] px-2.5 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-200 dark:hover:bg-slate-700"
            >
              {muted ? (
                <VolumeX className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span className="hidden sm:inline">
                {muted ? t.multiplayer.mutedLabel : t.multiplayer.soundOnLabel}
              </span>
            </button>

            {mySeatMeta && (
              <button
                type="button"
                onClick={() => setShowAvatarPicker((open) => !open)}
                className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-[#DDD5C4] bg-[#FBF9F4] px-2 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-200 dark:hover:bg-slate-700"
              >
                <PlayerAvatar
                  avatarId={mySeatMeta.avatar_id}
                  name={mySeatMeta.player_name}
                  role={mySeatMeta.role}
                  size="xs"
                  locale={locale}
                />
                <span>{t.multiplayer.avatar.changeBtn}</span>
              </button>
            )}

            <button
              type="button"
              onClick={handleLeaveRoom}
              disabled={isRoundBusy}
              className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-xs font-semibold text-rose-700 transition-colors hover:bg-rose-100 disabled:opacity-45 dark:border-rose-900/70 dark:bg-rose-950/40 dark:text-rose-300 dark:hover:bg-rose-950/70"
            >
              <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{t.multiplayer.leaveBtn}</span>
            </button>
          </div>
        </div>

        {showAvatarPicker && mySeatMeta && (
          <div className="mt-3 rounded-xl border border-[#DDD5C4] bg-slate-50/80 p-3.5 dark:border-[#264236] dark:bg-slate-900/80">
            <div className="mb-2.5 flex items-center justify-between gap-2">
              <span className="text-xs font-bold text-slate-800 dark:text-slate-100">
                {t.multiplayer.avatar.pickerTitle}
              </span>
              <button
                type="button"
                onClick={() => setShowAvatarPicker(false)}
                aria-label={t.multiplayer.avatar.closePicker}
                className="inline-flex h-7 w-7 items-center justify-center rounded-lg text-slate-500 transition-colors hover:bg-slate-200 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
            <AvatarPickerGrid
              selectedId={resolveAvatar(mySeatMeta.avatar_id, mySeatMeta.player_name, mySeatMeta.role).id}
              autoName={mySeatMeta.player_name}
              role={mySeatMeta.role}
              onSelect={handleUpdateLiveAvatar}
              locale={locale}
              hintText={t.multiplayer.avatar.boundToNameHint}
              compact
            />
          </div>
        )}

        {tableError && (
          <div
            role="alert"
            className="mt-3 rounded-xl border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-xs font-medium text-rose-800 dark:border-rose-800/70 dark:bg-rose-950/50 dark:text-rose-200 sm:text-sm"
          >
            {tableError}
          </div>
        )}
      </section>

      {/* Shared Blackjack Felt Table — Classic Monte Carlo Walnut Rim & Pine Velvet */}
      <div className="table-25d-rim rounded-[22px] p-1.5 sm:rounded-[34px] sm:p-3.5">
        <section
          ref={tableRef}
          className="table-25d-felt-well felt-surface relative overflow-hidden rounded-[17px] p-3 text-[#FBF9F4] sm:rounded-[26px] sm:p-7"
        >
        {/* Flying 3D 180° Flip Card Animation Overlay (Shoe → Player Hand) */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 z-40 overflow-visible"
          style={{ perspective: '1200px' }}
        >
          <AnimatePresence>
            {flyingCards.map((fly) => {
              const arcPeakY = Math.max(
                fly.height * 0.45,
                Math.min(fly.startY, fly.endY) - 48,
              );
              const midX = fly.startX + (fly.endX - fly.startX) * 0.48;
              const isFaceUpTarget = !fly.card.hidden;

              return (
                <motion.div
                  key={fly.id}
                  initial={{
                    x: fly.startX - fly.width / 2,
                    y: fly.startY - fly.height / 2,
                    scale: 0.72,
                    rotate: -18,
                    opacity: 1,
                  }}
                  animate={{
                    x: [
                      fly.startX - fly.width / 2,
                      midX - fly.width / 2,
                      fly.endX - fly.width / 2,
                    ],
                    y: [
                      fly.startY - fly.height / 2,
                      arcPeakY - fly.height / 2,
                      fly.endY - fly.height / 2,
                    ],
                    scale: [0.72, 1.16, 1],
                    rotate: [-18, -4, fly.endRotate],
                    opacity: [1, 1, 1],
                  }}
                  exit={{ opacity: 0, transition: { duration: 0.06 } }}
                  transition={{
                    duration: 0.66,
                    delay: fly.delay,
                    times: [0, 0.46, 1],
                    ease: [0.22, 1, 0.36, 1],
                  }}
                  style={{
                    position: 'absolute',
                    left: 0,
                    top: 0,
                    width: fly.width,
                    height: fly.height,
                    transformStyle: 'preserve-3d',
                    willChange: 'transform',
                  }}
                  onAnimationComplete={() => {
                    setFlyingCards((prev) => prev.filter((item) => item.id !== fly.id));
                  }}
                >
                  {/* Inner 3D 180-degree card flipper (starts face-down, flips to face-up mid-air) */}
                  <motion.div
                    initial={{ rotateY: 180 }}
                    animate={{ rotateY: isFaceUpTarget ? 0 : 180 }}
                    transition={{
                      duration: 0.48,
                      delay: fly.delay + 0.1,
                      ease: [0.22, 1, 0.36, 1],
                    }}
                    style={{
                      width: '100%',
                      height: '100%',
                      position: 'relative',
                      transformStyle: 'preserve-3d',
                    }}
                  >
                    {/* Front Face (0deg) */}
                    {isFaceUpTarget && (
                      <div className="card-3d-face absolute inset-0 rounded-lg shadow-[0_18px_32px_rgba(0,0,0,0.48)]">
                        <PlayingCardFace card={fly.card} />
                      </div>
                    )}

                    {/* Back Face (180deg — faces viewer as it leaves the shoe) */}
                    <div className="card-3d-face card-3d-back absolute inset-0 rounded-lg shadow-[0_16px_28px_rgba(0,0,0,0.5)]">
                      <PlayingCardBack label={t.card.hidden} />
                    </div>
                  </motion.div>
                </motion.div>
              );
            })}
          </AnimatePresence>
        </div>

        {/* Pokémon UNITE-inspired Active Player & Dealer Focus Spotlight */}
        <ActiveTurnSpotlight room={room} myPlayerId={myPlayerId} />

        {/* Shared Dealer Zone + Dynamic Drawable Deck Stack (side-by-side even on mobile) */}
        <div className="border-b border-[#D4AF37]/20 pb-3 sm:pb-6">
          <div className="flex flex-row items-center justify-between gap-2 sm:items-start sm:gap-6">
            {/* Spacer to keep Dealer hand centered on wider viewports */}
            <div className="hidden w-40 shrink-0 sm:block" aria-hidden="true" />

            {/* Dealer Cards & AI Thinking State */}
            <div className="flex min-w-0 flex-1 flex-col items-center">
              <div className="mb-2 flex flex-wrap items-center justify-center gap-1.5 text-[11px] font-semibold tracking-wider text-emerald-100/90 sm:mb-3 sm:gap-2.5 sm:text-xs">
                <div className="hidden sm:block">
                  <PlayerAvatar
                    avatarId={dealerHostSeat?.avatar_id ?? DEFAULT_DEALER_AVATAR_ID}
                    name={dealerHostSeat?.player_name ?? t.multiplayer.avatar.aiDealerName}
                    role="dealer"
                    size="sm"
                    isActive={isDealerTurnFocus}
                    isDimmed={hasAnyActiveTurnFocus && !isDealerTurnFocus}
                    isDealerBadge
                    locale={locale}
                  />
                </div>
                <span className="font-mono uppercase">{t.game.dealerLabel}</span>
                {dealerHostSeat && (
                  <>
                    <span aria-hidden="true" className="hidden sm:inline">·</span>
                    <span className="hidden items-center gap-1 font-semibold text-[#EAD07A] sm:inline-flex">
                      <Crown className="h-3.5 w-3.5" aria-hidden="true" />
                      {dealerHostSeat.player_name}
                      {dealerHostSeat.player_id === myPlayerId ? ` (${t.multiplayer.youTag})` : ''}
                    </span>
                  </>
                )}
                <span aria-hidden="true">·</span>
                {gameState ? (
                  <span className="font-mono tabular-nums text-[#EAD07A]">
                    {gameState.dealer.hole_card_revealed && gameState.dealer.total !== null
                      ? `${t.game.dealerTotalPrefix}${gameState.dealer.total}${
                          gameState.dealer.is_bust
                            ? t.game.dealerBust
                            : gameState.dealer.is_natural_blackjack
                              ? t.game.dealerNaturalBj
                              : gameState.dealer.is_soft
                                ? t.game.dealerSoft
                                : ''
                        }`
                      : t.game.dealerShowing(gameState.dealer.visible_total)}
                  </span>
                ) : (
                  <span className="text-emerald-200/80">{t.multiplayer.statusWaiting}</span>
                )}
              </div>

              {isDealerThinking && (
                <div
                  role="status"
                  aria-live="polite"
                  className="mb-2 inline-flex items-center gap-1.5 rounded-xl border border-[#D4AF37]/60 bg-[#D4AF37]/15 px-3 py-1 text-[11px] font-bold text-[#EAD07A] shadow-sm sm:mb-3 sm:gap-2 sm:px-3.5 sm:py-1.5 sm:text-xs"
                >
                  <span className="flex items-center gap-1" aria-hidden="true">
                    {[0, 1, 2].map((dot) => (
                      <motion.span
                        key={dot}
                        className="h-1.5 w-1.5 rounded-full bg-amber-300"
                        animate={
                          prefersReducedMotion
                            ? { opacity: 1 }
                            : { opacity: [0.3, 1, 0.3], scale: [0.85, 1.15, 0.85] }
                        }
                        transition={
                          prefersReducedMotion
                            ? { duration: 0 }
                            : { duration: 0.9, repeat: Infinity, delay: dot * 0.18 }
                        }
                      />
                    ))}
                  </span>
                  <span>{t.multiplayer.dealerThinkingTitle}</span>
                </div>
              )}

              {gameState && gameState.dealer.cards.length > 0 ? (
                <div className="flex flex-wrap items-center justify-center">
                  {gameState.dealer.cards.map((card, idx) => (
                    <PlayingCard
                      key={`dealer-${room.round_number}-${idx}`}
                      card={card}
                      index={idx}
                      totalCards={gameState.dealer.cards.length}
                      dealOrder={idx}
                    />
                  ))}
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-[#D4AF37]/30 bg-black/15 px-3 py-3 text-center text-[11px] text-emerald-100/85 sm:px-5 sm:py-4 sm:text-xs">
                  {t.multiplayer.emptySeatNotice}
                </div>
              )}

              <p className="mt-2.5 hidden text-center font-mono text-[11px] tracking-wide text-[#EAD07A]/85 sm:mt-4 sm:block">
                {t.game.tableBanner(room.config.stand_on_soft_17)}
              </p>
            </div>

            {/* Dynamic Drawable Deck Stack (compact scale on mobile to sit beside dealer) */}
            <div className="flex w-[112px] shrink-0 justify-center sm:w-40">
              <div className="origin-center scale-[0.72] -my-6 sm:my-0 sm:scale-100">
                <DeckStack
                  deckRemaining={room.deck_remaining}
                  totalDeckCards={room.total_deck_cards}
                  needsReshuffle={room.needs_reshuffle}
                  canDraw={isMyTurn && !actionPending}
                  drawPulseNonce={drawPulseNonce}
                  shoeAnchorRef={shoeAnchorRef}
                  suppressLocalPulse={suppressShoePulse || flyingCards.length > 0}
                  onDrawCard={() => handleAction('hit')}
                />
              </div>
            </div>
          </div>
        </div>

        {/* Turn / Dealer AI Status & Player Bankroll Strip */}
        <div className="my-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#D4AF37]/25 bg-black/25 px-3 py-2 text-[11px] sm:my-4 sm:gap-3 sm:px-4 sm:py-2.5 sm:text-sm">
          <div className="flex items-center gap-2">
            {isDealerThinking ? (
              <span className="font-semibold text-[#EAD07A]">
                {gameState?.dealer.hole_card_revealed
                  ? t.multiplayer.dealerDrawingBanner
                  : gameState &&
                      gameState.players.every((p) =>
                        p.hands.every(
                          (h) =>
                            h.cards.length === 2 &&
                            !h.is_stood &&
                            !h.is_doubled &&
                            !h.is_bust &&
                            !h.is_split_hand,
                        ),
                      )
                    ? t.multiplayer.dealerCheckingBjBanner
                    : t.multiplayer.dealerThinkingBanner}
              </span>
            ) : room.room_status === 'in_round' && activeSeatMeta ? (
              isMyTurn ? (
                <span className="font-semibold text-[#EAD07A]">{t.multiplayer.yourTurnBanner}</span>
              ) : (
                <span className="font-medium text-emerald-100">
                  {t.multiplayer.waitingForTurn(activeSeatMeta.player_name, activeSeatMeta.connected)}
                </span>
              )
            ) : room.room_status === 'settled' &&
              gameState &&
              (Boolean(gameState.dealer.is_natural_blackjack) ||
                gameState.players.every((p) =>
                  p.hands.some((h) => Boolean(h.is_natural_blackjack)),
                )) ? (
              <span className="font-semibold text-[#EAD07A]">
                {(() => {
                  const dealerBj = Boolean(gameState.dealer.is_natural_blackjack);
                  const myView = gameState.players.find((p) => p.player_id === myPlayerId);
                  const myBj = Boolean(
                    myView?.hands.some((h) => Boolean(h.is_natural_blackjack)),
                  );
                  if (dealerBj && myBj) return t.multiplayer.naturalBjBothBanner;
                  if (dealerBj) return t.multiplayer.naturalBjDealerBanner;
                  if (myBj) return t.multiplayer.naturalBjPlayerBanner;
                  return t.multiplayer.naturalBjTableBanner;
                })()}
              </span>
            ) : isDealerHost ? (
              <span className="inline-flex items-center gap-1.5 font-medium text-[#EAD07A]">
                <Shield className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>
                  {bettingSeats.length === 0
                    ? t.multiplayer.waitingPlayersForDealerHint
                    : t.multiplayer.dealerHostNotice}
                </span>
              </span>
            ) : isHost ? (
              <span className="font-medium text-emerald-100">{t.multiplayer.waitingJoinHint}</span>
            ) : (
              <span className="font-medium text-emerald-100">
                {t.multiplayer.waitingForHost(hostMeta?.player_name ?? room.host_player_id)}
              </span>
            )}
          </div>

          {mySeatMeta && mySeatMeta.role === 'player' && (
            <div className="flex flex-wrap items-center gap-3 font-mono text-xs font-semibold tabular-nums">
              <span className="text-[#EAD07A]">
                {t.multiplayer.bankrollTag}${mySeatMeta.bankroll.toFixed(0)}
              </span>
              <span aria-hidden="true" className="text-emerald-400/50">
                ·
              </span>
              <span className="text-emerald-200">
                {t.multiplayer.netProfitPrefix}
                {mySeatMeta.net_profit >= 0
                  ? `+$${mySeatMeta.net_profit.toFixed(0)}`
                  : `-$${Math.abs(mySeatMeta.net_profit).toFixed(0)}`}
              </span>
            </div>
          )}
        </div>

        {/* All Betting Players Sharing the Dealer — Self-first + horizontal swipeable opponents on mobile */}
        {bettingSeats.length > 0 ? (
          <div className="space-y-3 sm:grid sm:grid-cols-2 sm:gap-4 sm:space-y-0 lg:grid-cols-3">
            {mySeat && renderSeatCard(mySeat, false)}

            {otherSeats.length > 0 && (
              <>
                <p className="px-1 text-[11px] font-medium text-[#EAD07A]/80 sm:hidden">
                  {t.multiplayer.otherPlayersSwipeHint(otherSeats.length)}
                </p>
                <div className="flex gap-3 overflow-x-auto pb-1 snap-x snap-mandatory no-scrollbar sm:contents">
                  {otherSeats.map((seat) => renderSeatCard(seat, Boolean(mySeat) || otherSeats.length > 1))}
                </div>
              </>
            )}
          </div>
        ) : (
          <div className="rounded-2xl border border-dashed border-[#D4AF37]/30 bg-black/20 px-5 py-6 text-center text-xs text-emerald-100/85 sm:py-8 sm:text-sm">
            {t.multiplayer.noPlayersSeatedYet}
          </div>
        )}

        {/* Action & Round Controls (desktop / tablet inline inside felt table) */}
        <div className="mt-6 hidden border-t border-[#D4AF37]/20 pt-5 sm:block">
          {room.room_status === 'dealer_thinking' ? (
            <div className="flex items-center justify-center py-2 text-xs font-semibold text-[#EAD07A] sm:text-sm">
              {gameState?.dealer.hole_card_revealed
                ? t.multiplayer.dealerDrawingBanner
                : t.multiplayer.dealerThinkingBanner}
            </div>
          ) : room.room_status === 'in_round' ? (
            isDealerHost ? (
              <div className="flex items-center justify-center py-2 text-xs font-medium text-emerald-100 sm:text-sm">
                {activeSeatMeta
                  ? t.multiplayer.waitingForTurn(activeSeatMeta.player_name, activeSeatMeta.connected)
                  : t.multiplayer.statusInRound}
              </div>
            ) : (
              <div className="flex flex-wrap items-center justify-center gap-3">
                <button
                  type="button"
                  disabled={!isMyTurn || actionPending}
                  onClick={() => handleAction('hit')}
                  className="min-h-[44px] rounded-xl border border-[#EAD07A]/60 bg-[#D4AF37] px-5 py-2.5 text-sm font-bold text-[#1A1714] shadow-sm transition-all hover:bg-[#E2C258] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {t.game.actions.hit}
                </button>
                <button
                  type="button"
                  disabled={!isMyTurn || actionPending}
                  onClick={() => handleAction('stand')}
                  className="min-h-[44px] rounded-xl border border-[#FBF9F4]/30 bg-[#FBF9F4]/12 px-5 py-2.5 text-sm font-bold text-[#FBF9F4] transition-all hover:bg-[#FBF9F4]/20 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {t.game.actions.stand}
                </button>
                <button
                  type="button"
                  disabled={!canDouble || actionPending}
                  onClick={() => handleAction('double_down')}
                  className="min-h-[44px] rounded-xl border border-[#D4AF37]/45 bg-[#06241B]/75 px-5 py-2.5 text-sm font-bold text-[#EAD07A] transition-all hover:bg-[#0B3D2E] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {t.game.actions.doubleDown}
                </button>
                <button
                  type="button"
                  disabled={!canSplit || actionPending}
                  onClick={() => handleAction('split')}
                  className="min-h-[44px] rounded-xl border border-[#D4AF37]/45 bg-[#06241B]/75 px-5 py-2.5 text-sm font-bold text-[#EAD07A] transition-all hover:bg-[#0B3D2E] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {t.game.actions.split}
                </button>
              </div>
            )
          ) : (
            <div className="space-y-3">
              {playerBankrollLow && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#D4AF37]/45 bg-[#D4AF37]/12 px-4 py-2 text-xs font-medium text-[#EAD07A]">
                  <span>{t.multiplayer.lowBankrollWarning}</span>
                  <button
                    type="button"
                    disabled={wsStatus !== 'connected'}
                    onClick={handleReplenishBankroll}
                    className="rounded-lg bg-[#D4AF37] px-3 py-1 text-xs font-bold text-[#1A1714] transition-colors hover:bg-[#E2C258] disabled:opacity-45"
                  >
                    {t.multiplayer.replenishBankrollBtn}
                  </button>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-4">
                {!isDealerHost && mySeatMeta ? (
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-semibold text-[#FBF9F4]/90">
                      {t.multiplayer.yourBetLabel}:
                    </span>
                    {BET_PRESETS.map((amt) => {
                      const selected = mySeatMeta.bet === amt;
                      const exceedsBankroll = amt > mySeatMeta.bankroll;
                      return (
                        <button
                          key={amt}
                          type="button"
                          disabled={wsStatus !== 'connected' || exceedsBankroll}
                          onClick={() => handleChangeBet(amt)}
                          className={`rounded-lg border px-3 py-1.5 font-mono text-xs font-bold tabular-nums transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                            selected
                              ? 'border-[#EAD07A] bg-[#D4AF37] text-[#1A1714]'
                              : 'border-[#D4AF37]/25 bg-black/25 text-[#FBF9F4]/90 hover:bg-[#FBF9F4]/12'
                          }`}
                        >
                          ${amt}
                        </button>
                      );
                    })}
                    <button
                      type="button"
                      disabled={wsStatus !== 'connected'}
                      onClick={handleReplenishBankroll}
                      className="rounded-lg border border-[#D4AF37]/40 bg-[#06241B]/75 px-3 py-1.5 text-xs font-semibold text-[#EAD07A] transition-colors hover:bg-[#0B3D2E] disabled:opacity-40"
                    >
                      {t.multiplayer.replenishBankrollBtn}
                    </button>
                  </div>
                ) : (
                  <span className="text-xs font-semibold text-[#EAD07A]">
                    {t.multiplayer.dealerRoleBadge}
                  </span>
                )}

                <div className="flex flex-wrap items-center gap-2.5">
                  {isHost && room.round_number > 0 && (
                    <button
                      type="button"
                      disabled={actionPending || wsStatus !== 'connected'}
                      onClick={handleResetShoe}
                      className="inline-flex min-h-[42px] items-center gap-1.5 rounded-xl border border-[#FBF9F4]/25 bg-black/25 px-4 py-2 text-xs font-semibold text-[#FBF9F4] transition-colors hover:bg-[#FBF9F4]/12 disabled:opacity-45"
                    >
                      <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>{t.multiplayer.resetShoeBtn}</span>
                    </button>
                  )}

                  {isHost ? (
                    <button
                      type="button"
                      disabled={actionPending || wsStatus !== 'connected' || bettingSeats.length === 0}
                      onClick={handleStartRound}
                      className="min-h-[44px] rounded-xl border border-[#EAD07A]/60 bg-[#D4AF37] px-6 py-2.5 text-sm font-bold text-[#1A1714] shadow-sm transition-all hover:bg-[#E2C258] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-45"
                    >
                      {room.round_number === 0
                        ? t.multiplayer.startGameBtn
                        : t.multiplayer.dealNextRoundBtn}
                    </button>
                  ) : (
                    <span className="text-xs font-medium text-[#FBF9F4]/85">
                      {t.multiplayer.waitingForHost(hostMeta?.player_name ?? room.host_player_id)}
                    </span>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
        </section>
      </div>

      {/* Mobile Sticky Bottom Thumb-Zone Action Bar (docked directly above bottom nav) */}
      {isActive && (
        <div className="fixed inset-x-0 bottom-[calc(4rem+env(safe-area-inset-bottom))] z-30 border-t border-[#D4AF37]/40 bg-[#082B20]/96 px-2.5 py-2 backdrop-blur-md shadow-[0_-8px_24px_rgba(4,16,12,0.45)] sm:hidden">
          {room.room_status === 'dealer_thinking' ? (
            <div className="flex min-h-[44px] items-center justify-center text-xs font-semibold text-[#EAD07A]">
              {gameState?.dealer.hole_card_revealed
                ? t.multiplayer.dealerDrawingBanner
                : t.multiplayer.dealerThinkingBanner}
            </div>
          ) : room.room_status === 'in_round' ? (
            isDealerHost ? (
              <div className="flex min-h-[44px] items-center justify-center px-2 text-center text-xs font-medium text-[#FBF9F4]/90">
                {activeSeatMeta
                  ? t.multiplayer.waitingForTurn(activeSeatMeta.player_name, activeSeatMeta.connected)
                  : t.multiplayer.statusInRound}
              </div>
            ) : (
              <div className="grid grid-cols-4 gap-1.5">
                <button
                  type="button"
                  disabled={!isMyTurn || actionPending}
                  onClick={() => handleAction('hit')}
                  className="min-h-[46px] rounded-xl border border-[#EAD07A]/60 bg-[#D4AF37] px-1.5 text-xs font-bold text-[#1A1714] active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40 whitespace-nowrap"
                >
                  {t.game.actions.hit}
                </button>
                <button
                  type="button"
                  disabled={!isMyTurn || actionPending}
                  onClick={() => handleAction('stand')}
                  className="min-h-[46px] rounded-xl border border-[#FBF9F4]/30 bg-[#FBF9F4]/12 px-1.5 text-xs font-bold text-[#FBF9F4] active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40 whitespace-nowrap"
                >
                  {t.game.actions.stand}
                </button>
                <button
                  type="button"
                  disabled={!canDouble || actionPending}
                  onClick={() => handleAction('double_down')}
                  className="min-h-[46px] rounded-xl border border-[#D4AF37]/45 bg-[#06241B]/80 px-1.5 text-xs font-bold text-[#EAD07A] active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40 whitespace-nowrap"
                >
                  {t.game.actions.doubleDown}
                </button>
                <button
                  type="button"
                  disabled={!canSplit || actionPending}
                  onClick={() => handleAction('split')}
                  className="min-h-[46px] rounded-xl border border-[#D4AF37]/45 bg-[#06241B]/80 px-1.5 text-xs font-bold text-[#EAD07A] active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40 whitespace-nowrap"
                >
                  {t.game.actions.split}
                </button>
              </div>
            )
          ) : (
            <div className="flex items-center gap-2">
              {!isDealerHost && mySeatMeta ? (
                <div className="flex min-w-0 flex-1 items-center gap-1.5 overflow-x-auto no-scrollbar">
                  {playerBankrollLow ? (
                    <button
                      type="button"
                      disabled={wsStatus !== 'connected'}
                      onClick={handleReplenishBankroll}
                      className="min-h-[44px] shrink-0 rounded-xl bg-[#D4AF37] px-3 text-xs font-bold text-[#1A1714] disabled:opacity-45 whitespace-nowrap"
                    >
                      {t.multiplayer.replenishBankrollBtn}
                    </button>
                  ) : (
                    BET_PRESETS.map((amt) => {
                      const selected = mySeatMeta.bet === amt;
                      const exceedsBankroll = amt > mySeatMeta.bankroll;
                      return (
                        <button
                          key={amt}
                          type="button"
                          disabled={wsStatus !== 'connected' || exceedsBankroll}
                          onClick={() => handleChangeBet(amt)}
                          className={`min-h-[44px] shrink-0 rounded-xl border px-2.5 font-mono text-xs font-bold tabular-nums disabled:opacity-40 ${
                            selected
                              ? 'border-[#EAD07A] bg-[#D4AF37] text-[#1A1714]'
                              : 'border-[#D4AF37]/30 bg-black/25 text-[#FBF9F4]'
                          }`}
                        >
                          ${amt}
                        </button>
                      );
                    })
                  )}
                </div>
              ) : (
                <div className="flex min-w-0 flex-1 items-center gap-2">
                  {isHost && room.round_number > 0 && (
                    <button
                      type="button"
                      disabled={actionPending || wsStatus !== 'connected'}
                      onClick={handleResetShoe}
                      className="inline-flex min-h-[44px] shrink-0 items-center gap-1.5 rounded-xl border border-[#FBF9F4]/25 bg-black/25 px-3 text-xs font-semibold text-[#FBF9F4] disabled:opacity-45 whitespace-nowrap"
                    >
                      <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>{t.multiplayer.resetShoeBtn}</span>
                    </button>
                  )}
                </div>
              )}

              {isHost ? (
                <button
                  type="button"
                  disabled={actionPending || wsStatus !== 'connected' || bettingSeats.length === 0}
                  onClick={handleStartRound}
                  className="min-h-[44px] shrink-0 rounded-xl border border-[#EAD07A]/60 bg-[#D4AF37] px-4 text-xs font-bold text-[#1A1714] shadow-sm active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-45 whitespace-nowrap"
                >
                  {room.round_number === 0
                    ? t.multiplayer.startGameBtn
                    : t.multiplayer.dealNextRoundBtn}
                </button>
              ) : (
                <span className="shrink-0 text-[11px] font-medium text-[#EAD07A] whitespace-nowrap">
                  {t.multiplayer.statusWaiting}
                </span>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
