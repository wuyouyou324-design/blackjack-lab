import { AnimatePresence, motion, useReducedMotion } from 'motion/react';
import { Crown, Sparkles } from 'lucide-react';
import { DEFAULT_DEALER_AVATAR_ID, resolveAvatar } from '../constants/avatars';
import { usePreferences } from '../contexts/PreferencesContext';
import type { RoomPlayerPublic, RoomSnapshot } from '../types/blackjack';
import { PlayerAvatar } from './PlayerAvatar';

interface ActiveTurnSpotlightProps {
  room: RoomSnapshot;
  myPlayerId: string | null;
}

export function ActiveTurnSpotlight({ room, myPlayerId }: ActiveTurnSpotlightProps) {
  const { locale, t } = usePreferences();
  const prefersReducedMotion = useReducedMotion();

  const gameState = room.game_state;
  const bettingSeats = room.players.filter((p) => p.role === 'player');
  const dealerHostSeat = room.players.find((p) => p.role === 'dealer') ?? null;

  // Strictly derive turn focus from server-authoritative state — never guess client-side
  const isDealerTurn =
    room.room_status === 'dealer_thinking' ||
    room.dealer_thinking ||
    gameState?.phase === 'dealer_turn';

  const isPlayerTurn =
    !isDealerTurn &&
    gameState?.phase === 'player_turn' &&
    Boolean(gameState.active_player_id);

  const activePlayerSeat: RoomPlayerPublic | null = isPlayerTurn
    ? bettingSeats.find((p) => p.player_id === gameState?.active_player_id) ?? null
    : null;

  const hasActiveFocus = isDealerTurn || activePlayerSeat !== null;

  // Determine the spotlight entity to display prominently
  const spotlightKey = isDealerTurn
    ? 'dealer'
    : activePlayerSeat
      ? activePlayerSeat.player_id
      : room.room_status === 'settled'
        ? 'settled'
        : 'waiting';

  const dealerAvatarId = dealerHostSeat?.avatar_id ?? DEFAULT_DEALER_AVATAR_ID;
  const dealerDisplayName = dealerHostSeat?.player_name ?? t.multiplayer.avatar.aiDealerName;

  let heroAvatarId: string | null = dealerAvatarId;
  let heroName = dealerDisplayName;
  let heroRole: 'player' | 'dealer' = 'dealer';
  let heroStatus: string = t.multiplayer.avatar.statusWaitingRound;
  let heroMetric = '';
  let isHeroMe = false;

  if (isDealerTurn) {
    heroAvatarId = dealerAvatarId;
    heroName = dealerDisplayName;
    heroRole = 'dealer';
    heroStatus = gameState?.dealer.hole_card_revealed
      ? t.multiplayer.avatar.statusDealerDrawing
      : t.multiplayer.avatar.statusDealerThinking;
    if (gameState) {
      heroMetric =
        gameState.dealer.hole_card_revealed && gameState.dealer.total !== null
          ? `${t.game.dealerTotalPrefix}${gameState.dealer.total}`
          : t.game.dealerShowing(gameState.dealer.visible_total);
    }
    isHeroMe = Boolean(dealerHostSeat && dealerHostSeat.player_id === myPlayerId);
  } else if (activePlayerSeat) {
    heroAvatarId = activePlayerSeat.avatar_id;
    heroName = activePlayerSeat.player_name;
    heroRole = 'player';
    isHeroMe = activePlayerSeat.player_id === myPlayerId;
    heroStatus = !activePlayerSeat.connected
      ? t.multiplayer.avatar.statusActingOffline
      : isHeroMe
        ? t.multiplayer.avatar.statusActingYou
        : t.multiplayer.avatar.statusActingOther;
    const pv = gameState?.players.find((p) => p.player_id === activePlayerSeat.player_id);
    const activeHand =
      pv && gameState?.active_hand_index !== null && gameState?.active_hand_index !== undefined
        ? pv.hands[gameState.active_hand_index]
        : pv?.hands[0];
    if (activeHand) {
      const totalStr =
        activeHand.total !== null
          ? t.game.handTotal(activeHand.total, Boolean(activeHand.is_soft))
          : t.game.cardsHidden;
      heroMetric = `${totalStr} · $${activeHand.bet.toFixed(0)}`;
    } else {
      heroMetric = `${t.multiplayer.betPrefix}$${activePlayerSeat.bet.toFixed(0)}`;
    }
  } else if (room.room_status === 'settled') {
    heroAvatarId = dealerAvatarId;
    heroName = dealerDisplayName;
    heroRole = 'dealer';
    heroStatus = t.multiplayer.avatar.statusRoundSettled;
    if (gameState?.dealer.total !== null && gameState?.dealer.total !== undefined) {
      heroMetric = `${t.game.dealerTotalPrefix}${gameState.dealer.total}${
        gameState.dealer.is_bust ? t.game.dealerBust : ''
      }`;
    }
  } else {
    heroAvatarId = dealerAvatarId;
    heroName = dealerDisplayName;
    heroRole = 'dealer';
    heroStatus = t.multiplayer.avatar.statusWaitingRound;
    heroMetric = t.multiplayer.playersCount(bettingSeats.length, room.max_players);
  }

  const heroAvatarDef = resolveAvatar(heroAvatarId, heroName, heroRole);

  return (
    <div className="mb-3 overflow-hidden rounded-2xl border border-mc-gold/30 bg-black/28 shadow-inner sm:mb-5">
      {/* Main Spotlight Banner (Pokémon UNITE-inspired diagonal accent sweep) */}
      <div className="relative overflow-hidden px-3 py-2 sm:px-5 sm:py-4">
        <div
          aria-hidden="true"
          className={`pointer-events-none absolute inset-0 bg-gradient-to-r transition-colors duration-300 ${heroAvatarDef.heroSlashClass}`}
        />
        {/* Crisp angled accent slash */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -right-10 -top-8 h-32 w-48 -skew-x-12 bg-white/[0.04]"
        />

        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={spotlightKey}
            initial={
              prefersReducedMotion
                ? { opacity: 1 }
                : { opacity: 0, x: 18, scale: 0.985 }
            }
            animate={{ opacity: 1, x: 0, scale: 1 }}
            exit={
              prefersReducedMotion
                ? { opacity: 1 }
                : { opacity: 0, x: -16, scale: 0.985 }
            }
            transition={
              prefersReducedMotion
                ? { duration: 0 }
                : { duration: 0.24, ease: [0.22, 1, 0.36, 1] }
            }
            className="relative flex flex-wrap items-center justify-between gap-4"
          >
            <div className="flex min-w-0 items-center gap-2.5 sm:gap-4">
              <div className="scale-[0.82] sm:scale-100 -mx-1 -my-1 sm:mx-0 sm:my-0 shrink-0">
                <PlayerAvatar
                  avatarId={heroAvatarId}
                  name={heroName}
                  role={heroRole}
                  size="lg"
                  isActive={hasActiveFocus}
                  isDealerBadge={heroRole === 'dealer'}
                  connected={activePlayerSeat ? activePlayerSeat.connected : true}
                  locale={locale}
                />
              </div>

              <div className="min-w-0">
                <p className="flex items-center gap-1.5 font-mono text-[10px] font-bold tracking-[0.16em] text-mc-gold-bright uppercase">
                  {heroRole === 'dealer' ? (
                    <Crown className="h-3 w-3 shrink-0" aria-hidden="true" />
                  ) : (
                    <Sparkles className="h-3 w-3 shrink-0" aria-hidden="true" />
                  )}
                  <span>{t.multiplayer.avatar.focusEyebrow}</span>
                </p>

                <div className="mt-0.5 flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                  <h3 className="truncate font-display text-lg font-extrabold tracking-tight text-white sm:text-xl">
                    {heroName}
                  </h3>
                  {isHeroMe && (
                    <span className="text-xs font-bold text-mc-gold-bright">
                      ({t.multiplayer.youTag})
                    </span>
                  )}
                </div>

                <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs font-semibold text-emerald-100/90 tabular-nums">
                  <span
                    className={
                      hasActiveFocus
                        ? isDealerTurn
                          ? 'text-amber-200'
                          : isHeroMe
                            ? 'text-mc-gold-bright'
                            : 'text-emerald-200'
                        : 'text-emerald-200/80'
                    }
                  >
                    {heroStatus}
                  </span>

                  {isDealerTurn && !gameState?.dealer.hole_card_revealed && (
                    <span className="inline-flex items-center gap-1" aria-hidden="true">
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
                  )}

                  {heroMetric && (
                    <>
                      <span aria-hidden="true" className="text-emerald-300/40">
                        ·
                      </span>
                      <span className="font-mono text-amber-200/95">{heroMetric}</span>
                    </>
                  )}
                </div>
              </div>
            </div>

            {/* Active Round Indicator (concise right-aligned telemetry, zero pills) */}
            <div className="hidden text-right font-mono text-[11px] font-medium text-emerald-100/80 tabular-nums sm:block">
              <p className="font-bold text-white">{t.multiplayer.roundTag(room.round_number)}</p>
              <p className="mt-0.5 text-emerald-200/75">
                {t.game.cardsLeft(room.deck_remaining)}
              </p>
            </div>
          </motion.div>
        </AnimatePresence>
      </div>

      {/* Turn Roster Strip: Dealer + All Players (active enlarged, others visibly dimmed) */}
      <div
        role="list"
        aria-label={t.multiplayer.avatar.rosterAria}
        className="flex items-center gap-2 overflow-x-auto border-t border-mc-gold/20 bg-black/25 px-2.5 py-1.5 no-scrollbar sm:justify-center sm:gap-4 sm:px-4 sm:py-2.5"
      >
        {/* Dealer Roster Slot */}
        <div
          role="listitem"
          aria-current={isDealerTurn ? 'true' : undefined}
          className={`flex shrink-0 items-center gap-2 rounded-xl border px-2.5 py-1.5 transition-all duration-200 ${
            isDealerTurn
              ? 'border-mc-gold/85 bg-mc-gold/16 shadow-sm'
              : hasActiveFocus
                ? 'border-white/10 bg-black/15 opacity-55'
                : 'border-mc-gold/25 bg-black/20'
          }`}
        >
          <PlayerAvatar
            avatarId={dealerAvatarId}
            name={dealerDisplayName}
            role="dealer"
            size="sm"
            isActive={isDealerTurn}
            isDimmed={hasActiveFocus && !isDealerTurn}
            isDealerBadge
            locale={locale}
          />
          <div className="min-w-0 max-w-[92px]">
            <p className="truncate text-[11px] font-bold text-white">
              {dealerDisplayName}
            </p>
            <p className="truncate text-[10px] font-medium text-amber-200/90 tabular-nums">
              {isDealerTurn
                ? gameState?.dealer.hole_card_revealed
                  ? t.multiplayer.avatar.statusDealerDrawing
                  : t.multiplayer.avatar.statusDealerThinking
                : t.game.dealerLabel}
            </p>
          </div>
        </div>

        {/* Separator */}
        {bettingSeats.length > 0 && (
          <div aria-hidden="true" className="h-7 w-px shrink-0 bg-emerald-300/20" />
        )}

        {/* Seated Player Roster Slots */}
        {bettingSeats.map((seat) => {
          const isSeatActive = Boolean(activePlayerSeat && activePlayerSeat.player_id === seat.player_id);
          const isDim = hasActiveFocus && !isSeatActive;
          const pv = gameState?.players.find((p) => p.player_id === seat.player_id);
          const firstHand = pv?.hands[0];

          let seatSub: string = seat.connected ? t.multiplayer.onlineTag : t.multiplayer.offlineTag;
          if (isSeatActive) {
            seatSub =
              seat.player_id === myPlayerId
                ? t.multiplayer.avatar.statusActingYou
                : t.multiplayer.avatar.statusActingOther;
          } else if (firstHand?.is_bust) {
            seatSub = t.multiplayer.avatar.statusBusted;
          } else if (firstHand?.is_stood || room.room_status === 'dealer_thinking' || room.room_status === 'settled') {
            seatSub =
              firstHand?.total !== null && firstHand?.total !== undefined
                ? `${firstHand.total}`
                : t.multiplayer.avatar.statusDone;
          }

          return (
            <div
              key={seat.player_id}
              role="listitem"
              aria-current={isSeatActive ? 'true' : undefined}
              className={`flex shrink-0 items-center gap-2 rounded-xl border px-2.5 py-1.5 transition-all duration-200 ${
                isSeatActive
                  ? 'border-mc-gold/85 bg-mc-gold/16 shadow-sm'
                  : isDim
                    ? 'border-white/10 bg-black/15 opacity-55'
                    : 'border-mc-gold/25 bg-black/20'
              }`}
            >
              <PlayerAvatar
                avatarId={seat.avatar_id}
                name={seat.player_name}
                role="player"
                size="sm"
                isActive={isSeatActive}
                isDimmed={isDim}
                connected={seat.connected}
                showOnlineDot
                locale={locale}
              />
              <div className="min-w-0 max-w-[96px]">
                <p className="truncate text-[11px] font-bold text-white">
                  {seat.player_name}
                  {seat.player_id === myPlayerId ? ` (${t.multiplayer.youTag})` : ''}
                </p>
                <p
                  className={`truncate text-[10px] font-medium tabular-nums ${
                    isSeatActive
                      ? 'text-mc-gold-bright'
                      : !seat.connected
                        ? 'text-rose-300'
                        : 'text-emerald-200/80'
                  }`}
                >
                  {seatSub}
                </p>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
