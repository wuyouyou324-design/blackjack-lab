import type { CardView } from '../types/blackjack';
import { usePreferences } from '../contexts/PreferencesContext';

interface PlayingCardProps {
  card: CardView;
  index: number;
}

const SUIT_SYMBOLS: Record<string, string> = {
  Hearts: '♥',
  Diamonds: '♦',
  Clubs: '♣',
  Spades: '♠',
};

export function PlayingCard({ card, index }: PlayingCardProps) {
  const { t } = usePreferences();

  if (card.hidden) {
    return (
      <div
        aria-label={t.card.hiddenAria}
        className={`relative flex h-28 w-20 select-none flex-col items-center justify-center rounded-lg border border-emerald-200/40 bg-emerald-950 shadow-md ${
          index > 0 ? '-ml-4' : ''
        }`}
      >
        <div className="h-22 w-14 rounded border border-amber-300/35 bg-[repeating-linear-gradient(45deg,rgba(245,158,11,0.12),rgba(245,158,11,0.12)_4px,transparent_4px,transparent_8px)]" />
        <span className="absolute font-mono text-[10px] font-semibold tracking-widest text-amber-200/80">
          {t.card.hidden}
        </span>
      </div>
    );
  }

  const suit = card.suit ?? 'Spades';
  const rank = card.rank ?? '?';
  const symbol = SUIT_SYMBOLS[suit] ?? '♠';
  const isRed = suit === 'Hearts' || suit === 'Diamonds';
  const colorClass = isRed ? 'text-red-600' : 'text-slate-900';

  return (
    <div
      className={`relative flex h-28 w-20 select-none flex-col justify-between rounded-lg border border-slate-300 bg-white p-2 shadow-md transition-transform duration-150 hover:-translate-y-0.5 dark:border-slate-600 ${
        index > 0 ? '-ml-4' : ''
      }`}
    >
      <div className={`flex flex-col items-start leading-none ${colorClass}`}>
        <span className="font-mono text-sm font-bold tracking-tight">{rank}</span>
        <span className="text-xs">{symbol}</span>
      </div>

      <div className={`self-center text-2xl leading-none ${colorClass}`}>{symbol}</div>

      <div className={`flex rotate-180 flex-col items-start leading-none ${colorClass}`}>
        <span className="font-mono text-sm font-bold tracking-tight">{rank}</span>
        <span className="text-xs">{symbol}</span>
      </div>
    </div>
  );
}
