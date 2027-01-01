import type { RefObject } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'motion/react';
import { usePreferences } from '../contexts/PreferencesContext';
import { PlayingCardBack } from './PlayingCard';

interface DeckStackProps {
  deckRemaining: number;
  totalDeckCards: number;
  needsReshuffle?: boolean;
  canDraw?: boolean;
  drawPulseNonce: number;
  onDrawCard?: () => void;
  /** Optional ref attached to the dispensing slot card anchor for flying-card animations */
  shoeAnchorRef?: RefObject<HTMLDivElement | null>;
  /** Hide the generic ghost slide pulse when the caller is running its own full flip-to-hand flight */
  suppressLocalPulse?: boolean;
}

/**
 * Redrawn 3/4 isometric casino dealing shoe built with dark mahogany wood,
 * antique brass rails, smoked-acrylic side panels, dynamic stacked card strata,
 * a visible crimson cut card, and a recessed front dispensing slot.
 */
export function DeckStack({
  deckRemaining,
  totalDeckCards,
  needsReshuffle = false,
  canDraw = false,
  drawPulseNonce,
  onDrawCard,
  shoeAnchorRef,
  suppressLocalPulse = false,
}: DeckStackProps) {
  const { t } = usePreferences();
  const prefersReducedMotion = useReducedMotion();

  const safeTotal = Math.max(1, totalDeckCards);
  const ratio = Math.max(0, Math.min(1, deckRemaining / safeTotal));
  const hasCards = deckRemaining > 0;

  // Isometric card block geometry (viewBox 0 0 168 156)
  // Front-left dispensing mouth faces toward the player hands; back-right holds the stack.
  const maxStackUnits = 38;
  const stackLen = hasCards ? Math.max(5, Math.round(ratio * maxStackUnits)) : 0;

  // Slide the rear of the card block forward/down-left toward the dispensing mouth as cards deplete.
  // Direction vector along the shoe channel: from mouth (front-left) to rear (back-right)
  const ux = 0.84;
  const uy = -0.52;

  // Mouth card corners (base plane inside the acrylic lips)
  const mTL = { x: 40, y: 69 };
  const mTR = { x: 89, y: 94 };
  const mBR = { x: 75, y: 121 };
  const mBL = { x: 26, y: 96 };

  // Rear face corners (offset along channel proportional to remaining cards)
  const dx = ux * stackLen * 1.18;
  const dy = uy * stackLen * 1.18;
  const rTL = { x: mTL.x + dx, y: mTL.y + dy };
  const rTR = { x: mTR.x + dx, y: mTR.y + dy };
  const rBR = { x: mBR.x + dx, y: mBR.y + dy };
  const rBL = { x: mBL.x + dx, y: mBL.y + dy };

  // Vertical card-edge stratum lines along the right side wall & top ridge
  const stratumCount = hasCards ? Math.max(2, Math.min(14, Math.ceil(ratio * 14))) : 0;
  const stratumLines = Array.from({ length: stratumCount }, (_, i) => {
    const frac = (i + 0.6) / (stratumCount + 0.4);
    const sx = ux * stackLen * 1.18 * frac;
    const sy = uy * stackLen * 1.18 * frac;
    return {
      id: i,
      // Top edge line
      x1: mTL.x + sx,
      y1: mTL.y + sy,
      x2: mTR.x + sx,
      y2: mTR.y + sy,
      // Right side line
      x3: mTR.x + sx,
      y3: mTR.y + sy,
      x4: mBR.x + sx,
      y4: mBR.y + sy,
    };
  });

  // Crimson cut card sits near the back of the shoe (~18% from rear) or at the front when reshuffle is pending
  const cutFrac = needsReshuffle ? 0.08 : Math.min(0.86, 0.22 / Math.max(ratio, 0.22));
  const showCutCard = hasCards && (needsReshuffle || stackLen >= 10);
  const cOx = ux * stackLen * 1.18 * cutFrac;
  const cOy = uy * stackLen * 1.18 * cutFrac;

  const p = (pt: { x: number; y: number }) => `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
  const pct = Math.round(ratio * 100);

  return (
    <div className="flex flex-col items-center gap-2 select-none">
      <div className="relative h-[132px] w-[156px]">
        <button
          type="button"
          disabled={!canDraw || !hasCards}
          onClick={canDraw && hasCards ? onDrawCard : undefined}
          aria-label={
            canDraw && hasCards
              ? `${t.multiplayer.deckClickToHit} (${t.multiplayer.deckRemainingOf(deckRemaining, safeTotal)})`
              : t.multiplayer.deckRemainingOf(deckRemaining, safeTotal)
          }
          className={`group relative h-full w-full rounded-2xl focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-300 focus-visible:ring-offset-2 focus-visible:ring-offset-emerald-950 ${
            canDraw && hasCards ? 'cursor-pointer' : 'cursor-default'
          }`}
        >
          {/* Ambient golden rim aura when it is the viewer's turn to hit */}
          <div
            aria-hidden="true"
            className={`pointer-events-none absolute inset-x-3 bottom-3 top-6 rounded-full blur-xl transition-opacity duration-300 ${
              canDraw && hasCards
                ? 'bg-amber-400/28 opacity-100 group-hover:bg-amber-300/42'
                : 'opacity-0'
            }`}
          />

          <svg
            viewBox="0 0 168 152"
            className={`relative h-full w-full overflow-visible transition-transform duration-200 ease-out ${
              canDraw && hasCards ? 'group-hover:-translate-y-0.5' : ''
            }`}
            role="presentation"
            aria-hidden="true"
          >
            <defs>
              {/* Felt contact shadow */}
              <radialGradient id="shoe-ground-shadow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#021109" stopOpacity="0.82" />
                <stop offset="68%" stopColor="#021109" stopOpacity="0.34" />
                <stop offset="100%" stopColor="#021109" stopOpacity="0" />
              </radialGradient>

              {/* Mahogany outer chassis */}
              <linearGradient id="shoe-mahogany-top" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#5A3322" />
                <stop offset="48%" stopColor="#331B12" />
                <stop offset="100%" stopColor="#1D0E09" />
              </linearGradient>
              <linearGradient id="shoe-mahogany-side" x1="0%" y1="0%" x2="0%" y2="100%">
                <stop offset="0%" stopColor="#331B12" />
                <stop offset="55%" stopColor="#1F0F0A" />
                <stop offset="100%" stopColor="#120805" />
              </linearGradient>

              {/* Antique champagne gold rail & roller */}
              <linearGradient id="shoe-brass" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stopColor="#8A6B1C" />
                <stop offset="32%" stopColor="#EAD07A" />
                <stop offset="58%" stopColor="#D4AF37" />
                <stop offset="85%" stopColor="#F5E199" />
                <stop offset="100%" stopColor="#7A5B14" />
              </linearGradient>

              {/* Smoked acrylic wall */}
              <linearGradient id="shoe-acrylic" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#FBF9F4" stopOpacity="0.24" />
                <stop offset="45%" stopColor="#D8D2C5" stopOpacity="0.11" />
                <stop offset="100%" stopColor="#09130F" stopOpacity="0.52" />
              </linearGradient>

              {/* Card block ivory side strata */}
              <linearGradient id="shoe-cards-side" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#FBF9F4" />
                <stop offset="50%" stopColor="#E2DAC8" />
                <stop offset="100%" stopColor="#AEA48F" />
              </linearGradient>
              <linearGradient id="shoe-cards-top" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#FFFEFA" />
                <stop offset="55%" stopColor="#F2ECE0" />
                <stop offset="100%" stopColor="#CDC3AE" />
              </linearGradient>

              {/* Monte Carlo pine casino card back */}
              <linearGradient id="shoe-card-back" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#0F4D3A" />
                <stop offset="52%" stopColor="#0B3D2E" />
                <stop offset="100%" stopColor="#06241B" />
              </linearGradient>

              {/* Subtle lattice pattern for the visible front card back */}
              <pattern
                id="shoe-back-lattice"
                width="6"
                height="6"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <line x1="0" y1="0" x2="0" y2="6" stroke="#e5c171" strokeWidth="0.6" strokeOpacity="0.26" />
                <line x1="0" y1="0" x2="6" y2="0" stroke="#e5c171" strokeWidth="0.6" strokeOpacity="0.22" />
              </pattern>

              {/* Inner felt channel floor */}
              <linearGradient id="shoe-felt-bed" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#093822" />
                <stop offset="100%" stopColor="#03160d" />
              </linearGradient>

              {/* Gloss sheen across acrylic top lip */}
              <linearGradient id="shoe-gloss" x1="0%" y1="0%" x2="0%" y2="100%">
                <stop offset="0%" stopColor="#ffffff" stopOpacity="0.52" />
                <stop offset="100%" stopColor="#ffffff" stopOpacity="0" />
              </linearGradient>
            </defs>

            {/* 1. Ground contact shadow anchored beneath the angled shoe */}
            <ellipse cx="88" cy="116" rx="71" ry="27" fill="url(#shoe-ground-shadow)" transform="rotate(-17 88 116)" />

            {/* 2. Shoe base plinth (mahogany wood body) */}
            {/* Back-to-front wooden base tray */}
            <polygon
              points="16,102 98,50 156,79 74,132"
              fill="url(#shoe-mahogany-top)"
              stroke="#1b0b05"
              strokeWidth="1"
              strokeLinejoin="round"
            />
            {/* Front-left lower thickness */}
            <polygon
              points="16,102 74,132 74,139 16,109"
              fill="#2a130a"
              stroke="#140804"
              strokeWidth="0.8"
              strokeLinejoin="round"
            />
            {/* Front-right lower thickness */}
            <polygon
              points="74,132 156,79 156,86 74,139"
              fill="url(#shoe-mahogany-side)"
              stroke="#140804"
              strokeWidth="0.8"
              strokeLinejoin="round"
            />

            {/* Brass inlay trim stripe around the base lip */}
            <polyline
              points="17,104 74,134 155,81"
              fill="none"
              stroke="url(#shoe-brass)"
              strokeWidth="1.6"
              strokeOpacity="0.85"
              strokeLinecap="round"
              strokeLinejoin="round"
            />

            {/* 3. Recessed green felt card channel inside the shoe */}
            <polygon
              points="26,99 97,54 143,77 72,123"
              fill="url(#shoe-felt-bed)"
              stroke="#021109"
              strokeWidth="0.9"
            />

            {/* 4. Back mahogany sloped wall (far side) */}
            <polygon
              points="35,66 98,27 148,51 86,91"
              fill="url(#shoe-mahogany-side)"
              opacity="0.16"
            />
            {/* Rear solid brass-trimmed backstop plate */}
            <polygon
              points="96,26 150,53 150,76 96,49"
              fill="url(#shoe-mahogany-side)"
              stroke="#1e0e07"
              strokeWidth="1"
              strokeLinejoin="round"
            />
            <line
              x1="96"
              y1="26"
              x2="150"
              y2="53"
              stroke="url(#shoe-brass)"
              strokeWidth="1.5"
              strokeOpacity="0.7"
            />

            {/* Back translucent smoked-acrylic guide rail */}
            <polygon
              points="36,64 97,26 97,54 36,92"
              fill="url(#shoe-acrylic)"
              stroke="rgba(226,232,240,0.4)"
              strokeWidth="0.9"
              strokeLinejoin="round"
            />

            {/* 5. Weighted dark brass/slate rear wedge (pushes cards gently forward) */}
            {hasCards && (
              <g>
                <polygon
                  points={`${rTL.x + 2},${rTL.y - 1} ${rTR.x + 2},${rTR.y - 1} ${rTR.x + 12},${rTR.y - 7} ${rTL.x + 12},${rTL.y - 7}`}
                  fill="#334155"
                  stroke="#0f172a"
                  strokeWidth="0.8"
                  strokeLinejoin="round"
                />
                <polygon
                  points={`${rTR.x + 2},${rTR.y - 1} ${rTR.x + 12},${rTR.y - 7} ${rBR.x + 12},${rBR.y - 7} ${rBR.x + 2},${rBR.y - 1}`}
                  fill="#1e293b"
                  stroke="#0f172a"
                  strokeWidth="0.8"
                  strokeLinejoin="round"
                />
                <line
                  x1={rTL.x + 7}
                  y1={rTL.y - 4}
                  x2={rTR.x + 7}
                  y2={rTR.y - 4}
                  stroke="url(#shoe-brass)"
                  strokeWidth="1.4"
                  strokeOpacity="0.75"
                />
              </g>
            )}

            {/* 6. Dynamic Stacked Card Deck Block */}
            {hasCards ? (
              <g>
                {/* Top surface (warm ivory card top edges) */}
                <polygon
                  points={`${p(mTL)} ${p(rTL)} ${p(rTR)} ${p(mTR)}`}
                  fill="url(#shoe-cards-top)"
                  stroke="#9a907d"
                  strokeWidth="0.6"
                  strokeLinejoin="round"
                />
                {/* Right side surface (stacked ivory edges) */}
                <polygon
                  points={`${p(mTR)} ${p(rTR)} ${p(rBR)} ${p(mBR)}`}
                  fill="url(#shoe-cards-side)"
                  stroke="#8b816f"
                  strokeWidth="0.6"
                  strokeLinejoin="round"
                />

                {/* Crisp card-edge strata lines */}
                {stratumLines.map((line) => (
                  <g key={line.id} opacity="0.58">
                    <line
                      x1={line.x1}
                      y1={line.y1}
                      x2={line.x2}
                      y2={line.y2}
                      stroke="#9c9382"
                      strokeWidth="0.55"
                    />
                    <line
                      x1={line.x3}
                      y1={line.y3}
                      x2={line.x4}
                      y2={line.y4}
                      stroke="#78716c"
                      strokeWidth="0.55"
                    />
                  </g>
                ))}

                {/* Heart crimson cut card visibly tucked inside the shoe */}
                {showCutCard && (
                  <g>
                    <line
                      x1={mTL.x + cOx - 1.5}
                      y1={mTL.y + cOy - 2.5}
                      x2={mTR.x + cOx - 1.5}
                      y2={mTR.y + cOy - 2.5}
                      stroke={needsReshuffle ? '#E63946' : '#C81E2B'}
                      strokeWidth={needsReshuffle ? '2.4' : '1.9'}
                      strokeLinecap="round"
                    />
                    <line
                      x1={mTR.x + cOx - 1.5}
                      y1={mTR.y + cOy - 2.5}
                      x2={mBR.x + cOx - 1.5}
                      y2={mBR.y + cOy + 0.5}
                      stroke={needsReshuffle ? '#C81E2B' : '#9B1620'}
                      strokeWidth={needsReshuffle ? '2.4' : '1.9'}
                      strokeLinecap="round"
                    />
                  </g>
                )}

                {/* Front-facing next-to-draw card back right inside the shoe slot */}
                <g
                  className={
                    canDraw
                      ? 'transition-transform duration-200 ease-out group-hover:-translate-x-1.5 group-hover:translate-y-0.5'
                      : ''
                  }
                >
                  {/* Card outer face (deep emerald back) */}
                  <polygon
                    points={`${p(mTL)} ${p(mTR)} ${p(mBR)} ${p(mBL)}`}
                    fill="url(#shoe-card-back)"
                    stroke={canDraw ? '#fcd34d' : '#e2c57e'}
                    strokeWidth={canDraw ? '1.35' : '0.9'}
                    strokeLinejoin="round"
                  />
                  {/* Gold diamond lattice */}
                  <polygon
                    points={`${mTL.x + 2},${mTL.y + 4} ${mTR.x - 4},${mTR.y + 1.5} ${mBR.x - 2.5},${mBR.y - 3.5} ${mBL.x + 3.5},${mBL.y - 1.5}`}
                    fill="url(#shoe-back-lattice)"
                    stroke="#f1d58c"
                    strokeWidth="0.65"
                    strokeOpacity="0.62"
                    strokeLinejoin="round"
                  />
                  {/* Center embossed casino crest diamond */}
                  <polygon
                    points="57.5,87 65.5,95 57.5,103 49.5,95"
                    fill="#072617"
                    stroke="#ebd087"
                    strokeWidth="0.9"
                  />
                  <polygon
                    points="57.5,90.5 62,95 57.5,99.5 53,95"
                    fill="#e6c373"
                    fillOpacity="0.9"
                  />
                </g>
              </g>
            ) : (
              /* Empty tray label */
              <g opacity="0.6">
                <polygon
                  points={`${p(mTL)} ${p(mTR)} ${p(mBR)} ${p(mBL)}`}
                  fill="none"
                  stroke="#f1d58c"
                  strokeDasharray="3 3"
                  strokeWidth="1"
                />
              </g>
            )}

            {/* 7. Foreground smoked-acrylic side wall (wraps the right side of the deck) */}
            <polygon
              points="75,123 148,76 148,54 75,100"
              fill="url(#shoe-acrylic)"
              stroke={canDraw && hasCards ? '#fcd34d' : 'rgba(226,232,240,0.46)'}
              strokeWidth={canDraw && hasCards ? '1.1' : '0.9'}
              strokeLinejoin="round"
            />
            {/* Crisp specular highlight along top edge of the near acrylic wall */}
            <line
              x1="76"
              y1="99.5"
              x2="147"
              y2="54.5"
              stroke="url(#shoe-gloss)"
              strokeWidth="1.6"
              strokeLinecap="round"
            />

            {/* 8. Machined brass dispensing mouth frame & lip guide (front-left) */}
            {/* Top lip bar */}
            <polygon
              points="29,68 38,63 87,88 78,94"
              fill="#3c1e12"
              stroke="url(#shoe-brass)"
              strokeWidth="0.9"
              strokeLinejoin="round"
            />
            {/* Lower lip ramp */}
            <polygon
              points="18,98 26,95 75,120 67,125"
              fill="url(#shoe-brass)"
              fillOpacity="0.88"
              stroke="#5c3d13"
              strokeWidth="0.7"
              strokeLinejoin="round"
            />
            {/* Brass dispensing guide corner rivets */}
            <circle cx="81" cy="112" r="1.4" fill="#f3d482" stroke="#5c3d13" strokeWidth="0.5" />
            <circle cx="141" cy="73" r="1.4" fill="#f3d482" stroke="#5c3d13" strokeWidth="0.5" />
          </svg>

          {/* Invisible anchor centered on the dispensing mouth for flying-card origin measurements */}
          <div
            ref={shoeAnchorRef}
            aria-hidden="true"
            className="pointer-events-none absolute left-[24%] top-[44%] h-[2px] w-[2px]"
          />

          {/* Local subtle exit pulse when OTHER players or the dealer draw a card */}
          <AnimatePresence>
            {drawPulseNonce > 0 && !suppressLocalPulse && !prefersReducedMotion && (
              <motion.div
                key={drawPulseNonce}
                aria-hidden="true"
                initial={{ opacity: 0.96, x: 0, y: 0, rotate: -14, scale: 0.72 }}
                animate={{ opacity: 0, x: -72, y: 38, rotate: -28, scale: 0.62 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.34, ease: [0.16, 1, 0.3, 1] }}
                className="pointer-events-none absolute left-4 top-8 h-16 w-11 shadow-xl"
              >
                <PlayingCardBack />
              </motion.div>
            )}
          </AnimatePresence>
        </button>
      </div>

      {/* Unboxed Clean Caption & Slender Penetration Gauge */}
      <div className="flex w-full max-w-[146px] flex-col items-center gap-1 text-center">
        <div className="h-[3px] w-full overflow-hidden rounded-full bg-black/45">
          <div
            className={`h-full rounded-full transition-all duration-300 ${
              needsReshuffle ? 'bg-mc-crimson' : canDraw ? 'bg-mc-gold' : 'bg-mc-gold/60'
            }`}
            style={{ width: `${pct}%` }}
          />
        </div>
        <p className="font-mono text-[11px] font-semibold tabular-nums text-mc-ivory/90">
          <span className="text-mc-gold-bright">{t.multiplayer.deckShoeTitle}</span>
          <span aria-hidden="true" className="mx-1 text-mc-gold/45">·</span>
          <span>{t.multiplayer.deckRemainingOf(deckRemaining, safeTotal)}</span>
        </p>
        {canDraw && hasCards ? (
          <p className="text-[11px] font-bold text-mc-gold-bright">
            {t.multiplayer.deckClickToHit}
          </p>
        ) : needsReshuffle ? (
          <p className="text-[10px] font-medium text-[#F49AA1]">
            {t.game.tableStatus.reshufflePending}
          </p>
        ) : null}
      </div>
    </div>
  );
}
