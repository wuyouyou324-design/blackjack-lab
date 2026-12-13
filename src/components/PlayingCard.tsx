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
}

const SUIT_SYMBOLS: Record<string, string> = {
  Hearts: '♥',
  Diamonds: '♦',
  Clubs: '♣',
  Spades: '♠',
};

export function PlayingCard({
  card,
  index,
  totalCards = 2,
  dealOrder = index,
  animateDeal = true,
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
  const symbol = suit ? (SUIT_SYMBOLS[suit] ?? '♠') : '';
  const isRed = suit === 'Hearts' || suit === 'Diamonds';
  const colorClass = isRed ? 'text-red-600' : 'text-slate-900';

  return (
    <motion.div
      initial={
        prefersReducedMotion || !animateDeal
          ? { opacity: 1, x: 0, y: 0, scale: 1, rotate: fanAngle }
          : { opacity: 0, x: 110, y: -90, scale: 0.78, rotate: -14 }
      }
      animate={{ opacity: 1, x: 0, y: 0, scale: 1, rotate: fanAngle }}
      transition={
        prefersReducedMotion
          ? { duration: 0 }
          : {
              duration: 0.34,
              delay: dealDelay,
              ease: [0.16, 1, 0.3, 1],
            }
      }
      style={{ zIndex: index + 1 }}
      className={`card-3d-scene relative select-none ${index > 0 ? '-ml-5 sm:-ml-4' : ''}`}
    >
      <div
        aria-label={card.hidden ? t.card.hiddenAria : `${rank ?? ''} ${suit ?? ''}`.trim()}
        style={{ transform: `rotateY(${flipAngle}deg)` }}
        className="card-3d-inner relative h-22 w-15 sm:h-28 sm:w-20"
      >
        {/* Front Face: populated ONLY when backend sets hidden=false */}
        {!card.hidden && (
          <div className="card-3d-face absolute inset-0 flex flex-col justify-between rounded-lg border border-slate-300/90 bg-gradient-to-b from-white to-slate-50 p-1.5 shadow-[0_6px_14px_rgba(0,0,0,0.34),0_1px_0_#cbd5e1] sm:p-2">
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
        )}

        {/* Card Back Face */}
        <div className="card-3d-face card-3d-back absolute inset-0 flex flex-col items-center justify-center rounded-lg border border-amber-200/45 bg-gradient-to-br from-[#0e4429] via-[#092e1c] to-[#051b10] p-1.5 shadow-[0_6px_14px_rgba(0,0,0,0.4)]">
          <div className="flex h-full w-full items-center justify-center rounded border border-amber-300/40 bg-[repeating-linear-gradient(45deg,rgba(217,179,108,0.14),rgba(217,179,108,0.14)_3px,transparent_3px,transparent_7px)]">
            <div className="rounded border border-amber-300/35 bg-[#072617]/90 px-1.5 py-0.5">
              <span className="font-mono text-[9px] font-semibold tracking-widest text-amber-200/90 sm:text-[10px]">
                {t.card.hidden}
              </span>
            </div>
          </div>
        </div>
      </div>
    </motion.div>
  );
}
