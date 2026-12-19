import { AnimatePresence, motion, useReducedMotion } from 'motion/react';
import { usePreferences } from '../contexts/PreferencesContext';

interface DeckStackProps {
  deckRemaining: number;
  totalDeckCards: number;
  needsReshuffle?: boolean;
  canDraw?: boolean;
  drawPulseNonce: number;
  onDrawCard?: () => void;
}

export function DeckStack({
  deckRemaining,
  totalDeckCards,
  needsReshuffle = false,
  canDraw = false,
  drawPulseNonce,
  onDrawCard,
}: DeckStackProps) {
  const { t } = usePreferences();
  const prefersReducedMotion = useReducedMotion();

  const safeTotal = Math.max(1, totalDeckCards);
  const ratio = Math.max(0, Math.min(1, deckRemaining / safeTotal));
  const stackThicknessPx = deckRemaining <= 0 ? 0 : Math.max(3, Math.round(3 + ratio * 21));
  const edgeLayers = deckRemaining <= 0 ? 0 : Math.max(1, Math.min(10, Math.ceil(ratio * 10)));

  return (
    <div className="flex flex-col items-center gap-2 select-none">
      <div className="relative flex flex-col items-center justify-end pb-1" style={{ minHeight: 138 }}>
        {/* 3D Shoe Tray Base */}
        <div
          aria-hidden="true"
          className="h-22 w-15 rounded-xl border border-amber-300/25 bg-black/35 shadow-inner sm:h-28 sm:w-20"
        />

        {deckRemaining > 0 ? (
          <button
            type="button"
            disabled={!canDraw}
            onClick={canDraw ? onDrawCard : undefined}
            aria-label={
              canDraw
                ? `${t.multiplayer.deckClickToHit} (${t.multiplayer.deckRemainingOf(deckRemaining, safeTotal)})`
                : t.multiplayer.deckRemainingOf(deckRemaining, safeTotal)
            }
            className={`group absolute bottom-1 flex flex-col items-center focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-300 ${
              canDraw ? 'cursor-pointer' : 'cursor-default'
            }`}
          >
            {/* Dynamic Stacked Deck Thickness */}
            <div
              className="relative transition-transform duration-200 ease-out group-hover:-translate-y-1 group-disabled:translate-y-0"
              style={{
                marginBottom: `${stackThicknessPx}px`,
                transitionProperty: 'margin-bottom, transform',
                transitionDuration: prefersReducedMotion ? '0ms' : '300ms',
              }}
            >
              {/* Layered Side Thickness Under the Top Card */}
              <div
                aria-hidden="true"
                className="absolute inset-x-0.5 top-full overflow-hidden rounded-b-lg border-x border-b border-slate-400/80 bg-gradient-to-b from-slate-200 via-slate-300 to-slate-400 shadow-[0_8px_16px_rgba(0,0,0,0.45)] transition-all duration-300"
                style={{
                  height: `${stackThicknessPx}px`,
                  backgroundImage:
                    'repeating-linear-gradient(180deg, rgba(255,255,255,0.92) 0px, rgba(255,255,255,0.92) 1.5px, rgba(148,163,184,0.75) 1.5px, rgba(148,163,184,0.75) 3px)',
                }}
              >
                {/* Red cut-card line visible near the bottom when reshuffle is pending */}
                {needsReshuffle && edgeLayers >= 1 && (
                  <div className="h-[2px] w-full bg-rose-500/90" />
                )}
              </div>

              {/* Top Drawable Card Back */}
              <div
                className={`relative flex h-22 w-15 flex-col items-center justify-center rounded-lg border bg-gradient-to-br from-[#0e4429] via-[#092e1c] to-[#051b10] p-1.5 shadow-[0_4px_12px_rgba(0,0,0,0.42)] transition-shadow sm:h-28 sm:w-20 ${
                  canDraw
                    ? 'border-amber-300 ring-2 ring-amber-300/45 group-hover:shadow-[0_0_20px_rgba(252,211,77,0.45)]'
                    : 'border-amber-200/45'
                }`}
              >
                <div className="flex h-full w-full flex-col items-center justify-center gap-1 rounded border border-amber-300/40 bg-[repeating-linear-gradient(45deg,rgba(217,179,108,0.14),rgba(217,179,108,0.14)_3px,transparent_3px,transparent_7px)]">
                  <div className="rounded border border-amber-300/40 bg-[#072617]/90 px-1.5 py-0.5 text-center">
                    <span className="block font-mono text-[9px] font-bold tracking-widest text-amber-200/95">
                      {t.multiplayer.deckShoeTitle}
                    </span>
                  </div>
                  <span className="font-mono text-[10px] font-bold tabular-nums text-emerald-100">
                    {deckRemaining}
                  </span>
                </div>
              </div>

              {/* Smooth Drawn Card Launch Animation */}
              <AnimatePresence>
                {drawPulseNonce > 0 && !prefersReducedMotion && (
                  <motion.div
                    key={drawPulseNonce}
                    aria-hidden="true"
                    initial={{ opacity: 0.96, x: 0, y: 0, rotate: 0, scale: 1 }}
                    animate={{ opacity: 0, x: -96, y: 58, rotate: -16, scale: 0.84 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.34, ease: [0.16, 1, 0.3, 1] }}
                    className="pointer-events-none absolute inset-0 flex items-center justify-center rounded-lg border border-amber-200/60 bg-gradient-to-br from-[#0e4429] via-[#092e1c] to-[#051b10] p-1.5 shadow-lg"
                  >
                    <div className="h-full w-full rounded border border-amber-300/40 bg-[repeating-linear-gradient(45deg,rgba(217,179,108,0.14),rgba(217,179,108,0.14)_3px,transparent_3px,transparent_7px)]" />
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </button>
        ) : (
          <div className="absolute bottom-1 flex h-22 w-15 items-center justify-center rounded-lg border border-dashed border-amber-300/35 bg-black/25 text-center sm:h-28 sm:w-20">
            <span className="px-1 font-mono text-[10px] font-semibold text-amber-200/80">0</span>
          </div>
        )}
      </div>

      {/* Caption */}
      <div className="text-center">
        <p className="font-mono text-[11px] font-semibold tabular-nums text-emerald-100/90">
          {t.multiplayer.deckRemainingOf(deckRemaining, safeTotal)}
        </p>
        {canDraw ? (
          <p className="mt-0.5 text-[11px] font-bold text-amber-300">
            {t.multiplayer.deckClickToHit}
          </p>
        ) : needsReshuffle ? (
          <p className="mt-0.5 text-[10px] font-medium text-rose-300">
            {t.game.tableStatus.reshufflePending}
          </p>
        ) : null}
      </div>
    </div>
  );
}
