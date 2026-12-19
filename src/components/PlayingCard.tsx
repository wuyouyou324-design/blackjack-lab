import { useEffect, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { usePreferences } from '../contexts/PreferencesContext';
import type { CardView } from '../types/blackjack';

interface PlayingCardProps {
  card: CardView;
  index: number;
  totalCards?: number;
  dealOrder?: number;
  animateDeal?: boolean;
  hiddenForFlight?: boolean;
  slotKey?: string;
}

export const SUIT_SYMBOLS: Record<string, string> = {
  Hearts: '♥',
  Diamonds: '♦',
  Clubs: '♣',
  Spades: '♠',
};

export function PlayingCardFace({ card }: { card: CardView }) {
  const suit = card.suit ?? 'Spades';
  const rank = card.rank ?? '?';
  const symbol = SUIT_SYMBOLS[suit] ?? '♠';
  const isRed = suit === 'Hearts' || suit === 'Diamonds';
  const colorClass = isRed ? 'text-red-600' : 'text-slate-900';

  return (
    <div className="flex h-full w-full flex-col justify-between rounded-lg border border-slate-300/90 bg-gradient-to-b from-white to-slate-50 p-1.5 shadow-[0_6px_14px_rgba(0,0,0,0.34),0_1px_0_#cbd5e1] sm:p-2">
      <div className={`flex flex-col items-start leading-none ${colorClass}`}>
        <span className="font-mono text-xs font-bold tracking-tight sm:text-sm">{rank}</span>
        <span className="text-[10px] sm:text-xs">{symbol}</span>
      </div>

      <div className={`self-center text-xl leading-none sm:text-2xl ${colorClass}`}>
        {symbol}
      </div>

      <div className={`flex rotate-180 flex-col items-start leading-none ${colorClass}`}>
        <span className="font-mono text-xs font-bold tracking-tight sm:text-sm">{rank}</span>
        <span className="text-[10px] sm:text-xs">{symbol}</span>
      </div>
    </div>
  );
}

export function PlayingCardBack({ label }: { label?: string }) {
  return (
    <div className="flex h-full w-full flex-col items-center justify-center rounded-lg border border-amber-200/55 bg-gradient-to-br from-[#115132] via-[#092f1c] to-[#051a10] p-1.5 shadow-[0_6px_14px_rgba(0,0,0,0.42)]">
      <div className="relative flex h-full w-full items-center justify-center overflow-hidden rounded border border-amber-300/45 bg-[repeating-linear-gradient(45deg,rgba(217,179,108,0.16),rgba(217,179,108,0.16)_2px,transparent_2px,transparent_6px),repeating-linear-gradient(-45deg,rgba(217,179,108,0.1),rgba(217,179,108,0.1)_2px,transparent_2px,transparent_6px)]">
        <div className="flex items-center justify-center rounded border border-amber-300/45 bg-[#072617]/95 px-1.5 py-0.5 shadow-inner">
          {label ? (
            <span className="font-mono text-[9px] font-semibold tracking-widest text-amber-200/95 sm:text-[10px]">
              {label}
            </span>
          ) : (
            <svg viewBox="0 0 24 24" className="h-3.5 w-3.5 text-amber-300/90" fill="currentColor" aria-hidden="true">
              <path d="M12 2L14.8 9.2L22 12L14.8 14.8L12 22L9.2 14.8L2 12L9.2 9.2L12 2Z" />
            </svg>
          )}
        </div>
      </div>
    </div>
  );
}

export function PlayingCard({
  card,
  index,
  totalCards = 2,
  dealOrder = index,
  animateDeal = true,
  hiddenForFlight = false,
  slotKey,
}: PlayingCardProps) {
  const { t } = usePreferences();
  const prefersReducedMotion = useReducedMotion();
  const prevHiddenRef = useRef<boolean>(card.hidden);
  const [flipAngle, setFlipAngle] = useState<number>(card.hidden ? 180 : 0);

  useEffect(() => {
    const wasHidden = prevHiddenRef.current;
    prevHiddenRef.current = card.hidden;

    if (card.hidden) {
      setFlipAngle(180);
      return;
    }

    if (wasHidden && !card.hidden && !prefersReducedMotion) {
      setFlipAngle(180);
      const raf = window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
          setFlipAngle(0);
        });
      });
      return () => window.cancelAnimationFrame(raf);
    }

    setFlipAngle(0);
  }, [card.hidden, prefersReducedMotion]);

  const fanAngle = totalCards > 1 ? (index - (totalCards - 1) / 2) * 2.1 : 0;
  const dealDelay = prefersReducedMotion || !animateDeal ? 0 : Math.min(dealOrder, 8) * 0.13;

  const suit = !card.hidden ? (card.suit ?? 'Spades') : null;
  const rank = !card.hidden ? (card.rank ?? '?') : null;

  return (
    <motion.div
      initial={
        prefersReducedMotion || !animateDeal
          ? { opacity: hiddenForFlight ? 0 : 1, x: 0, y: 0, scale: 1, rotate: fanAngle }
          : { opacity: 0, x: 110, y: -90, scale: 0.78, rotate: -14 }
      }
      animate={{ opacity: hiddenForFlight ? 0 : 1, x: 0, y: 0, scale: 1, rotate: fanAngle }}
      transition={
        prefersReducedMotion || hiddenForFlight
          ? { duration: 0 }
          : animateDeal
            ? {
                duration: 0.34,
                delay: dealDelay,
                ease: [0.16, 1, 0.3, 1],
              }
            : { duration: 0 }
      }
      style={{ zIndex: index + 1 }}
      data-card-slot={slotKey}
      className={`card-3d-scene relative select-none ${index > 0 ? '-ml-5 sm:-ml-4' : ''}`}
    >
      <div
        aria-label={card.hidden ? t.card.hiddenAria : `${rank ?? ''} ${suit ?? ''}`.trim()}
        style={{ transform: `rotateY(${flipAngle}deg)` }}
        className="card-3d-inner relative h-22 w-15 sm:h-28 sm:w-20"
      >
        {/* Front Face: populated ONLY when backend sets hidden=false */}
        {!card.hidden && (
          <div className="card-3d-face absolute inset-0">
            <PlayingCardFace card={card} />
          </div>
        )}

        {/* Card Back Face */}
        <div className="card-3d-face card-3d-back absolute inset-0">
          <PlayingCardBack label={t.card.hidden} />
        </div>
      </div>
    </motion.div>
  );
}
