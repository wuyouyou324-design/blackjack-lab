import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Copy,
  LogOut,
  RefreshCw,
  RotateCcw,
  Users,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
} from 'lucide-react';
import {
  buildWsUrl,
  createMultiplayerRoom,
  fetchMultiplayerRoom,
  joinMultiplayerRoom,
} from '../api/client';
import { usePreferences } from '../contexts/PreferencesContext';
import { formatOutcomeLabel } from '../i18n/translations';
import type {
  DealMode,
  HandOutcome,
  PlayerAction,
  PublicHandView,
  RoomSnapshot,
  RoomWsServerMessage,
} from '../types/blackjack';
import { playTone } from '../utils/sound';
import { PlayingCard } from './PlayingCard';

type WsConnectionStatus = 'idle' | 'connecting' | 'connected' | 'reconnecting' | 'disconnected';

const BET_PRESETS = [10, 25, 50, 100, 250];
const MAX_RECONNECT_ATTEMPTS = 6;

function outcomeToneClass(outcome: HandOutcome | string): string {
  switch (outcome) {
    case 'natural_blackjack':
      return 'text-amber-300';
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

export function MultiplayerRoomView() {
  const { locale, t } = usePreferences();

  // Lobby form state
  const [createName, setCreateName] = useState<string>('');
  const [createBet, setCreateBet] = useState<number>(50);
  const [createDecks, setCreateDecks] = useState<number>(6);
  const [createSoft17, setCreateSoft17] = useState<boolean>(true);
  const [createDealMode, setCreateDealMode] = useState<DealMode>('face_up');

  const [joinCode, setJoinCode] = useState<string>('');
  const [joinName, setJoinName] = useState<string>('');
  const [joinBet, setJoinBet] = useState<number>(50);

  const [submitting, setSubmitting] = useState<'create' | 'join' | null>(null);
  const [lobbyError, setLobbyError] = useState<string | null>(null);

  // Active room session held strictly in React state (never localStorage/sessionStorage)
  const [sessionCreds, setSessionCreds] = useState<{
    roomCode: string;
    playerId: string;
    playerToken: string;
  } | null>(null);
  const [room, setRoom] = useState<RoomSnapshot | null>(null);
  const [wsStatus, setWsStatus] = useState<WsConnectionStatus>('idle');
  const [reconnectAttempt, setReconnectAttempt] = useState<number>(0);
  const [reconnectNonce, setReconnectNonce] = useState<number>(0);
  const [tableError, setTableError] = useState<string | null>(null);
  const [copiedCode, setCopiedCode] = useState<boolean>(false);
  const [muted, setMuted] = useState<boolean>(false);
  const [actionPending, setActionPending] = useState<boolean>(false);

  const wsRef = useRef<WebSocket | null>(null);
  const intentionalCloseRef = useRef<boolean>(false);
  const reconnectTimerRef = useRef<number | null>(null);
  const heartbeatTimerRef = useRef<number | null>(null);
  const prevPhaseRef = useRef<string | null>(null);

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

            if (msg.event === 'round_started' || msg.event === 'action_performed') {
              if (nextPhase === 'settled' && prevPhase !== 'settled') {
                playTone('win', muted);
              } else {
                playTone('deal', muted);
              }
            }
          } else if (msg.type === 'error') {
            setActionPending(false);
            setTableError(msg.message);
            if (msg.code === 'unauthorized' || msg.code === 'room_not_found') {
              intentionalCloseRef.current = true;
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

        if (intentionalCloseRef.current || ev.code === 1000 || ev.code === 4401 || ev.code === 4404) {
          setWsStatus('disconnected');
          return;
        }

        if (retryCount < MAX_RECONNECT_ATTEMPTS) {
          retryCount += 1;
          setReconnectAttempt(retryCount);
          setWsStatus('reconnecting');
          setTableError(t.multiplayer.errors.wsDropped);
          const delayMs = Math.min(8000, 900 * Math.pow(1.6, retryCount - 1));
          reconnectTimerRef.current = window.setTimeout(() => {
            connectSocket(true);
          }, delayMs);
        } else {
          setWsStatus('disconnected');
          setTableError(t.multiplayer.errors.wsDropped);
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
  }, [clearTimers, muted, reconnectNonce, sessionCreds, t.multiplayer.errors.wsDropped]);

  const sendWsMessage = useCallback((payload: Record<string, unknown>): boolean => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    ws.send(JSON.stringify(payload));
    return true;
  }, []);

  const handleCreateRoom = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = createName.trim();
    if (!cleaned) {
      setLobbyError(t.multiplayer.errors.nameRequired);
      return;
    }
    setSubmitting('create');
    setLobbyError(null);
    try {
      const res = await createMultiplayerRoom({
        player_name: cleaned,
        initial_bet: createBet,
        deal_mode: createDealMode,
        num_decks: createDecks,
        stand_on_soft_17: createSoft17,
      });
      prevPhaseRef.current = res.room.game_state?.phase ?? null;
      setRoom(res.room);
      setSessionCreds({
        roomCode: res.room_code,
        playerId: res.player_id,
        playerToken: res.player_token,
      });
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
    setSubmitting('join');
    setLobbyError(null);
    try {
      const res = await joinMultiplayerRoom(cleanedCode, {
        player_name: cleanedName,
        initial_bet: joinBet,
      });
      prevPhaseRef.current = res.room.game_state?.phase ?? null;
      setRoom(res.room);
      setSessionCreds({
        roomCode: res.room_code,
        playerId: res.player_id,
        playerToken: res.player_token,
      });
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

  const handleLeaveRoom = () => {
    if (room?.room_status === 'in_round') {
      setTableError(t.multiplayer.errors.cannotLeaveMidRound);
      return;
    }
    intentionalCloseRef.current = true;
    sendWsMessage({ type: 'leave_room' });
    clearTimers();
    if (wsRef.current) {
      wsRef.current.close(1000);
      wsRef.current = null;
    }
    setSessionCreds(null);
    setRoom(null);
    setTableError(null);
    prevPhaseRef.current = null;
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
    if (room?.room_status === 'in_round') return;
    setTableError(null);
    if (!sendWsMessage({ type: 'set_bet', bet })) {
      setTableError(t.multiplayer.errors.wsDropped);
    }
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

  const myPlayerId = sessionCreds?.playerId ?? room?.my_player_id ?? null;
  const mySeatMeta = room?.players.find((p) => p.player_id === myPlayerId) ?? null;
  const isHost = Boolean(myPlayerId && room && room.host_player_id === myPlayerId);
  const hostMeta = room?.players.find((p) => p.player_id === room.host_player_id) ?? null;

  const gameState = room?.game_state ?? null;
  const activePlayerId = gameState?.active_player_id ?? null;
  const activeHandIdx = gameState?.active_hand_index ?? null;
  const activeSeatMeta = room?.players.find((p) => p.player_id === activePlayerId) ?? null;

  const isMyTurn = Boolean(
    gameState &&
      gameState.phase === 'player_turn' &&
      myPlayerId &&
      activePlayerId === myPlayerId &&
      wsStatus === 'connected',
  );

  const myActiveHand: PublicHandView | null =
    isMyTurn && gameState && activeHandIdx !== null
      ? gameState.players.find((p) => p.player_id === myPlayerId)?.hands[activeHandIdx] ?? null
      : null;

  const canDouble =
    isMyTurn &&
    myActiveHand !== null &&
    canDoubleHand(myActiveHand, room?.config.allow_double_after_split ?? true);
  const canSplit =
    isMyTurn &&
    myActiveHand !== null &&
    canSplitHand(myActiveHand, room?.config.split_by_value ?? true);

  // Keyboard shortcuts strictly when it's your active turn
  useEffect(() => {
    if (!room) return;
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
  }, [actionPending, canDouble, canSplit, handleAction, isMyTurn, room]);

  // Lobby Screen
  if (!room || !sessionCreds) {
    return (
      <div className="space-y-6">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827] sm:p-6">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-emerald-900 text-amber-300 dark:bg-emerald-800">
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
            className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827] sm:p-6"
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

              <div>
                <label className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.multiplayer.playerNameLabel}
                </label>
                <input
                  type="text"
                  maxLength={32}
                  value={createName}
                  onChange={(e) => setCreateName(e.target.value)}
                  placeholder={t.multiplayer.playerNamePlaceholder}
                  className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 outline-none transition-colors focus:border-emerald-600 focus:ring-2 focus:ring-emerald-600/20 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                />
              </div>

              <div>
                <span className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.multiplayer.initialBetLabel}
                </span>
                <div className="flex flex-wrap gap-2">
                  {BET_PRESETS.map((amt) => (
                    <button
                      key={amt}
                      type="button"
                      onClick={() => setCreateBet(amt)}
                      className={`rounded-lg border px-3 py-1.5 font-mono text-xs font-semibold tabular-nums transition-colors ${
                        createBet === amt
                          ? 'border-emerald-700 bg-emerald-800 text-white dark:border-emerald-500 dark:bg-emerald-700'
                          : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700'
                      }`}
                    >
                      ${amt}
                    </button>
                  ))}
                </div>
              </div>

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
                            ? 'border-emerald-700 bg-emerald-800 text-white dark:border-emerald-500 dark:bg-emerald-700'
                            : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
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
                          ? 'border-emerald-700 bg-emerald-800 text-white dark:border-emerald-500 dark:bg-emerald-700'
                          : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
                      }`}
                    >
                      S17
                    </button>
                    <button
                      type="button"
                      onClick={() => setCreateSoft17(false)}
                      className={`flex-1 rounded-lg border py-1.5 text-xs font-semibold transition-colors ${
                        !createSoft17
                          ? 'border-emerald-700 bg-emerald-800 text-white dark:border-emerald-500 dark:bg-emerald-700'
                          : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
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
                          ? 'border-emerald-700 bg-emerald-800 text-white dark:border-emerald-500 dark:bg-emerald-700'
                          : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
                      }`}
                    >
                      {t.game.faceUpBtn}
                    </button>
                    <button
                      type="button"
                      onClick={() => setCreateDealMode('face_down')}
                      className={`flex-1 rounded-lg border py-1.5 text-xs font-semibold transition-colors ${
                        createDealMode === 'face_down'
                          ? 'border-emerald-700 bg-emerald-800 text-white dark:border-emerald-500 dark:bg-emerald-700'
                          : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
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
              className="mt-6 min-h-[44px] w-full rounded-xl bg-emerald-800 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-emerald-900 disabled:opacity-50 dark:bg-emerald-700 dark:hover:bg-emerald-600"
            >
              {submitting === 'create' ? t.multiplayer.creatingBtn : t.multiplayer.createBtn}
            </button>
          </form>

          {/* Join Room Form */}
          <form
            onSubmit={handleJoinRoom}
            className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827] sm:p-6"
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
                  className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 font-mono text-sm font-bold tracking-widest uppercase text-slate-900 outline-none transition-colors focus:border-emerald-600 focus:ring-2 focus:ring-emerald-600/20 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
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
                  onChange={(e) => setJoinName(e.target.value)}
                  placeholder={t.multiplayer.playerNamePlaceholder}
                  className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 outline-none transition-colors focus:border-emerald-600 focus:ring-2 focus:ring-emerald-600/20 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                />
              </div>

              <div>
                <span className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t.multiplayer.initialBetLabel}
                </span>
                <div className="flex flex-wrap gap-2">
                  {BET_PRESETS.map((amt) => (
                    <button
                      key={amt}
                      type="button"
                      onClick={() => setJoinBet(amt)}
                      className={`rounded-lg border px-3 py-1.5 font-mono text-xs font-semibold tabular-nums transition-colors ${
                        joinBet === amt
                          ? 'border-emerald-700 bg-emerald-800 text-white dark:border-emerald-500 dark:bg-emerald-700'
                          : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700'
                      }`}
                    >
                      ${amt}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <button
              type="submit"
              disabled={submitting !== null}
              className="mt-6 min-h-[44px] w-full rounded-xl border border-emerald-700 bg-white px-4 py-2.5 text-sm font-semibold text-emerald-800 transition-colors hover:bg-emerald-50 disabled:opacity-50 dark:border-emerald-600 dark:bg-slate-900 dark:text-emerald-300 dark:hover:bg-emerald-950/40"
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
        : t.multiplayer.statusSettled;

  const wsLabel =
    wsStatus === 'connected'
      ? t.multiplayer.wsConnected
      : wsStatus === 'connecting'
        ? t.multiplayer.wsConnecting
        : wsStatus === 'reconnecting'
          ? t.multiplayer.wsReconnecting(reconnectAttempt)
          : t.multiplayer.wsDisconnected;

  return (
    <div className="space-y-5">
      {/* Room Header & Connection Strip */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-[#111827] sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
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
                className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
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
              <span>{t.multiplayer.playersCount(room.players.length, room.max_players)}</span>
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
                  : 'border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-800/70 dark:bg-amber-950/50 dark:text-amber-300'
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
              className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{t.multiplayer.syncBtn}</span>
            </button>

            <button
              type="button"
              onClick={() => setMuted((m) => !m)}
              aria-label={muted ? t.game.unmuteAria : t.game.muteAria}
              className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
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

            <button
              type="button"
              onClick={handleLeaveRoom}
              disabled={room.room_status === 'in_round'}
              className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-xs font-semibold text-rose-700 transition-colors hover:bg-rose-100 disabled:opacity-45 dark:border-rose-900/70 dark:bg-rose-950/40 dark:text-rose-300 dark:hover:bg-rose-950/70"
            >
              <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{t.multiplayer.leaveBtn}</span>
            </button>
          </div>
        </div>

        {tableError && (
          <div
            role="alert"
            className="mt-3 rounded-xl border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-xs font-medium text-rose-800 dark:border-rose-800/70 dark:bg-rose-950/50 dark:text-rose-200 sm:text-sm"
          >
            {tableError}
          </div>
        )}
      </section>

      {/* Shared Blackjack Felt Table */}
      <section className="relative overflow-hidden rounded-3xl border border-emerald-800/70 bg-[radial-gradient(ellipse_at_top,#0f5c3a_0%,#093d26_58%,#062618_100%)] p-5 text-white shadow-xl sm:p-7">
        {/* Shared Dealer Area */}
        <div className="flex flex-col items-center border-b border-emerald-400/20 pb-6">
          <div className="mb-3 flex flex-wrap items-center justify-center gap-2 text-xs font-semibold tracking-wider text-emerald-100/90">
            <span className="font-mono uppercase">{t.game.dealerLabel}</span>
            <span aria-hidden="true">·</span>
            {gameState ? (
              <span className="font-mono tabular-nums text-amber-200">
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

          {gameState && gameState.dealer.cards.length > 0 ? (
            <div className="flex flex-wrap items-center justify-center">
              {gameState.dealer.cards.map((card, idx) => (
                <PlayingCard
                  key={`dealer-${room.round_number}-${idx}-${card.hidden ? 'h' : `${card.rank}${card.suit}`}`}
                  card={card}
                  index={idx}
                  totalCards={gameState.dealer.cards.length}
                />
              ))}
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-emerald-300/30 bg-black/15 px-5 py-4 text-center text-xs text-emerald-100/85">
              {t.multiplayer.emptySeatNotice}
            </div>
          )}

          <p className="mt-4 text-center font-mono text-[11px] tracking-wide text-amber-200/85">
            {t.game.tableBanner(room.config.stand_on_soft_17)}
          </p>
        </div>

        {/* Turn Status Banner */}
        <div className="my-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-300/25 bg-black/25 px-4 py-2.5 text-xs sm:text-sm">
          {room.room_status === 'in_round' && activeSeatMeta ? (
            isMyTurn ? (
              <span className="font-semibold text-amber-300">{t.multiplayer.yourTurnBanner}</span>
            ) : (
              <span className="font-medium text-emerald-100">
                {t.multiplayer.waitingForTurn(activeSeatMeta.player_name, activeSeatMeta.connected)}
              </span>
            )
          ) : isHost ? (
            <span className="font-medium text-emerald-100">{t.multiplayer.waitingJoinHint}</span>
          ) : (
            <span className="font-medium text-emerald-100">
              {t.multiplayer.waitingForHost(hostMeta?.player_name ?? room.host_player_id)}
            </span>
          )}

          {mySeatMeta && (
            <span className="font-mono text-xs font-semibold tabular-nums text-emerald-200">
              {t.multiplayer.netProfitPrefix}
              {mySeatMeta.net_profit >= 0
                ? `+$${mySeatMeta.net_profit.toFixed(0)}`
                : `-$${Math.abs(mySeatMeta.net_profit).toFixed(0)}`}
            </span>
          )}
        </div>

        {/* All Seated Players Sharing the Dealer */}
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {room.players.map((seat) => {
            const playerView = gameState?.players.find((p) => p.player_id === seat.player_id) ?? null;
            const isActiveSeat =
              gameState?.phase === 'player_turn' && activePlayerId === seat.player_id;
            const isMe = seat.player_id === myPlayerId;

            return (
              <div
                key={seat.player_id}
                className={`rounded-2xl border p-4 transition-all ${
                  isActiveSeat
                    ? 'border-amber-300 bg-black/35 shadow-[0_0_0_2px_rgba(252,211,77,0.35)]'
                    : isMe
                      ? 'border-emerald-300/45 bg-black/25'
                      : 'border-emerald-400/20 bg-black/15'
                }`}
              >
                <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2 border-b border-emerald-300/15 pb-2">
                  <div>
                    <div className="flex flex-wrap items-center gap-1.5 text-sm font-bold text-white">
                      <span>{seat.player_name}</span>
                      {isMe && (
                        <span className="text-xs font-semibold text-amber-300">
                          ({t.multiplayer.youTag})
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 text-[11px] font-medium text-emerald-200/85 tabular-nums">
                      {seat.is_host && (
                        <>
                          <span className="text-amber-200">{t.multiplayer.hostTag}</span>
                          <span aria-hidden="true"> · </span>
                        </>
                      )}
                      <span className={seat.connected ? 'text-emerald-300' : 'text-rose-300'}>
                        {seat.connected ? t.multiplayer.onlineTag : t.multiplayer.offlineTag}
                      </span>
                      <span aria-hidden="true"> · </span>
                      <span>
                        {t.multiplayer.betPrefix}${seat.bet.toFixed(0)}
                      </span>
                      <span aria-hidden="true"> · </span>
                      <span>
                        {seat.net_profit >= 0
                          ? `+$${seat.net_profit.toFixed(0)}`
                          : `-$${Math.abs(seat.net_profit).toFixed(0)}`}
                      </span>
                    </p>
                  </div>

                  {isActiveSeat && (
                    <span className="font-mono text-[11px] font-bold tracking-wide text-amber-300 uppercase">
                      {t.game.activeTurn}
                    </span>
                  )}
                </div>

                {playerView && playerView.hands.length > 0 ? (
                  <div className="space-y-3">
                    {playerView.hands.map((hand, handIdx) => {
                      const isThisActiveHand =
                        isActiveSeat && activeHandIdx === handIdx;
                      return (
                        <div
                          key={`${seat.player_id}-hand-${handIdx}`}
                          className={`rounded-xl border p-2.5 ${
                            isThisActiveHand
                              ? 'border-amber-300/70 bg-emerald-950/50'
                              : 'border-white/10 bg-black/15'
                          }`}
                        >
                          <div className="flex flex-wrap items-center justify-center py-1">
                            {hand.cards.map((card, cIdx) => (
                              <PlayingCard
                                key={`${seat.player_id}-${room.round_number}-${handIdx}-${cIdx}-${
                                  card.hidden ? 'h' : `${card.rank}${card.suit}`
                                }`}
                                card={card}
                                index={cIdx}
                                totalCards={hand.cards.length}
                              />
                            ))}
                          </div>

                          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs tabular-nums">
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
                              className={`mt-1.5 font-mono text-[11px] font-bold tracking-wide tabular-nums ${outcomeToneClass(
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
                  <div className="flex h-24 items-center justify-center rounded-xl border border-dashed border-emerald-300/20 text-xs text-emerald-200/65">
                    {t.multiplayer.statusWaiting}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Action & Round Controls */}
        <div className="mt-6 border-t border-emerald-400/20 pt-5">
          {room.room_status === 'in_round' ? (
            <div className="flex flex-wrap items-center justify-center gap-3">
              <button
                type="button"
                disabled={!isMyTurn || actionPending}
                onClick={() => handleAction('hit')}
                className="min-h-[44px] rounded-xl bg-amber-400 px-5 py-2.5 text-sm font-bold text-slate-950 shadow-sm transition-all hover:bg-amber-300 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
              >
                {t.game.actions.hit}
              </button>
              <button
                type="button"
                disabled={!isMyTurn || actionPending}
                onClick={() => handleAction('stand')}
                className="min-h-[44px] rounded-xl border border-white/25 bg-white/15 px-5 py-2.5 text-sm font-bold text-white transition-all hover:bg-white/25 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
              >
                {t.game.actions.stand}
              </button>
              <button
                type="button"
                disabled={!canDouble || actionPending}
                onClick={() => handleAction('double_down')}
                className="min-h-[44px] rounded-xl border border-emerald-300/40 bg-emerald-950/60 px-5 py-2.5 text-sm font-bold text-emerald-100 transition-all hover:bg-emerald-900 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
              >
                {t.game.actions.doubleDown}
              </button>
              <button
                type="button"
                disabled={!canSplit || actionPending}
                onClick={() => handleAction('split')}
                className="min-h-[44px] rounded-xl border border-emerald-300/40 bg-emerald-950/60 px-5 py-2.5 text-sm font-bold text-emerald-100 transition-all hover:bg-emerald-900 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
              >
                {t.game.actions.split}
              </button>
            </div>
          ) : (
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-emerald-100">
                  {t.multiplayer.yourBetLabel}:
                </span>
                {BET_PRESETS.map((amt) => {
                  const selected = mySeatMeta?.bet === amt;
                  return (
                    <button
                      key={amt}
                      type="button"
                      disabled={wsStatus !== 'connected'}
                      onClick={() => handleChangeBet(amt)}
                      className={`rounded-lg border px-3 py-1.5 font-mono text-xs font-bold tabular-nums transition-colors ${
                        selected
                          ? 'border-amber-300 bg-amber-400 text-slate-950'
                          : 'border-white/20 bg-black/20 text-emerald-100 hover:bg-white/15'
                      }`}
                    >
                      ${amt}
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                {isHost && room.round_number > 0 && (
                  <button
                    type="button"
                    disabled={actionPending || wsStatus !== 'connected'}
                    onClick={handleResetShoe}
                    className="inline-flex min-h-[42px] items-center gap-1.5 rounded-xl border border-white/25 bg-black/25 px-4 py-2 text-xs font-semibold text-emerald-100 transition-colors hover:bg-white/15 disabled:opacity-45"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{t.multiplayer.resetShoeBtn}</span>
                  </button>
                )}

                {isHost ? (
                  <button
                    type="button"
                    disabled={actionPending || wsStatus !== 'connected'}
                    onClick={handleStartRound}
                    className="min-h-[44px] rounded-xl bg-amber-400 px-6 py-2.5 text-sm font-bold text-slate-950 shadow-sm transition-all hover:bg-amber-300 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    {room.round_number === 0
                      ? t.multiplayer.startGameBtn
                      : t.multiplayer.dealNextRoundBtn}
                  </button>
                ) : (
                  <span className="text-xs font-medium text-emerald-100/90">
                    {t.multiplayer.waitingForHost(hostMeta?.player_name ?? room.host_player_id)}
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
