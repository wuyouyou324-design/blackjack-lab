import { useEffect, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { FastForward } from 'lucide-react';
import { usePreferences } from '../contexts/PreferencesContext';

interface ShuffleAnimationProps {
  active: boolean;
  numDecks: number;
  onComplete: () => void;
  onSkip: () => void;
}

type ShuffleStage = 'stack' | 'split' | 'riffle' | 'square';

const VISUAL_CARDS = [0, 1, 2, 3, 4, 5, 6, 7];

export function ShuffleAnimation({ active, numDecks, onComplete, onSkip }: ShuffleAnimationProps) {
  const { t } = usePreferences();
  const prefersReducedMotion = useReducedMotion();
  const [stage, setStage] = useState<ShuffleStage>('stack');
  const completedRef = useRef<boolean>(false);

  useEffect(() => {
    if (!active) {
      completedRef.current = false;
      setStage('stack');
      return;
    }

    completedRef.current = false;
    setStage('stack');

    if (prefersReducedMotion) {
      const quickTimer = window.setTimeout(() => {
        if (!completedRef.current) {
          completedRef.current = true;
          onComplete();
        }
      }, 180);
      return () => window.clearTimeout(quickTimer);
    }

    const t1 = window.setTimeout(() => setStage('split'), 320);
    const t2 = window.setTimeout(() => setStage('riffle'), 780);
    const t3 = window.setTimeout(() => setStage('square'), 1480);
    const t4 = window.setTimeout(() => {
      if (!completedRef.current) {
        completedRef.current = true;
        onComplete();
      }
    }, 1920);

    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
      window.clearTimeout(t3);
      window.clearTimeout(t4);
    };
  }, [active, onComplete, prefersReducedMotion]);

  if (!active) {
    return null;
  }

  const handleSkipClick = () => {
    if (completedRef.current) return;
    completedRef.current = true;
    onSkip();
  };

  const stageLabel =
    stage === 'stack'
      ? t.game.shuffle.stageStack
      : stage === 'split'
        ? t.game.shuffle.stageSplit
        : stage === 'riffle'
          ? t.game.shuffle.stageRiffle
          : t.game.shuffle.stageSquare;

  return (
    <div
      role="status"
      aria-live="polite"
      className="absolute inset-0 z-30 flex flex-col items-center justify-center rounded-2xl bg-[#041f12]/88 px-6 backdrop-blur-[2px]"
    >
      <div className="mb-4 text-center">
        <p className="font-display text-base font-semibold tracking-wide text-amber-200 sm:text-lg">
          {t.game.shuffle.title(numDecks)}
        </p>
        <p className="mt-1 text-xs text-emerald-100/80">{stageLabel}</p>
      </div>

      <div
        className="relative flex h-36 w-64 items-center justify-center sm:h-40 sm:w-80"
        style={{ perspective: '900px' }}
      >
        {VISUAL_CARDS.map((idx) => {
          const isLeftHalf = idx % 2 === 0;
          const halfIndex = Math.floor(idx / 2);

          let x = (idx - 3.5) * 0.6;
          let y = -idx * 1.4;
          let rotate = (idx - 3.5) * 0.4;
          let rotateY = 0;

          if (stage === 'split') {
            x = isLeftHalf ? -62 - halfIndex * 1.5 : 62 + halfIndex * 1.5;
            y = -halfIndex * 2.2;
            rotate = isLeftHalf ? -7 : 7;
            rotateY = isLeftHalf ? 8 : -8;
          } else if (stage === 'riffle') {
            x = isLeftHalf ? -12 + halfIndex * 1.5 : 12 - halfIndex * 1.5;
            y = -idx * 2.6 + (isLeftHalf ? -4 : 4);
            rotate = isLeftHalf ? -3.5 : 3.5;
          } else if (stage === 'square') {
            x = 0;
            y = -idx * 1.1;
            rotate = 0;
          }

          return (
            <motion.div
              key={idx}
              initial={false}
              animate={{ x, y, rotate, rotateY }}
              transition={
                prefersReducedMotion
                  ? { duration: 0 }
                  : {
                      duration: 0.36,
                      delay: stage === 'riffle' ? idx * 0.045 : 0,
                      ease: [0.22, 1, 0.36, 1],
                    }
              }
              style={{ zIndex: idx + 1 }}
              className="absolute h-26 w-18 rounded-lg border border-amber-200/50 bg-gradient-to-br from-[#0f482b] via-[#092f1d] to-[#051a0f] p-1.5 shadow-[0_8px_16px_rgba(0,0,0,0.45)] sm:h-28 sm:w-20"
            >
              <div className="flex h-full w-full items-center justify-center rounded border border-amber-300/40 bg-[repeating-linear-gradient(45deg,rgba(217,179,108,0.16),rgba(217,179,108,0.16)_3px,transparent_3px,transparent_7px)]">
                <span className="font-mono text-[9px] font-semibold tracking-widest text-amber-200/80">
                  BJ LAB
                </span>
              </div>
            </motion.div>
          );
        })}
      </div>

      <button
        type="button"
        onClick={handleSkipClick}
        className="mt-5 inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-amber-300/40 bg-black/35 px-4 py-2 text-xs font-semibold text-amber-100 transition-colors hover:bg-black/55 focus-visible:outline-2 focus-visible:outline-amber-300 whitespace-nowrap"
      >
        <FastForward className="h-3.5 w-3.5" aria-hidden="true" />
        <span>{t.game.shuffle.skipBtn}</span>
      </button>
    </div>
  );
}
