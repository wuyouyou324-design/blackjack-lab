import { useEffect, useState } from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { Crown, UserRound } from 'lucide-react';
import { getAvatarLabel, resolveAvatar } from '../constants/avatars';
import type { RoomRole } from '../types/blackjack';

export type AvatarSize = 'xs' | 'sm' | 'md' | 'lg' | 'xl';

interface PlayerAvatarProps {
  avatarId?: string | null;
  name: string;
  role?: RoomRole;
  size?: AvatarSize;
  isActive?: boolean;
  isDimmed?: boolean;
  isDealerBadge?: boolean;
  connected?: boolean;
  showOnlineDot?: boolean;
  locale?: 'zh-TW' | 'en';
  className?: string;
}

const SIZE_CLASSES: Record<AvatarSize, { frame: string; text: string; icon: string; badge: string; dot: string }> = {
  xs: {
    frame: 'h-5 w-5 rounded-md',
    text: 'text-[8px]',
    icon: 'h-3 w-3',
    badge: 'h-3 w-3 -top-1 -right-1',
    dot: 'h-2 w-2 -bottom-0.5 -right-0.5',
  },
  sm: {
    frame: 'h-9 w-9 rounded-xl',
    text: 'text-[11px]',
    icon: 'h-4 w-4',
    badge: 'h-4 w-4 -top-1 -right-1',
    dot: 'h-2.5 w-2.5 -bottom-0.5 -right-0.5',
  },
  md: {
    frame: 'h-12 w-12 rounded-xl',
    text: 'text-xs',
    icon: 'h-5 w-5',
    badge: 'h-5 w-5 -top-1.5 -right-1.5',
    dot: 'h-3 w-3 -bottom-0.5 -right-0.5',
  },
  lg: {
    frame: 'h-16 w-16 rounded-2xl',
    text: 'text-sm',
    icon: 'h-7 w-7',
    badge: 'h-5 w-5 -top-1.5 -right-1.5',
    dot: 'h-3.5 w-3.5 -bottom-0.5 -right-0.5',
  },
  xl: {
    frame: 'h-20 w-20 sm:h-24 sm:w-24 rounded-2xl',
    text: 'text-base',
    icon: 'h-9 w-9',
    badge: 'h-6 w-6 -top-2 -right-2',
    dot: 'h-3.5 w-3.5 bottom-0 right-0',
  },
};

export function PlayerAvatar({
  avatarId,
  name,
  role = 'player',
  size = 'md',
  isActive = false,
  isDimmed = false,
  isDealerBadge = false,
  connected = true,
  showOnlineDot = false,
  locale = 'zh-TW',
  className = '',
}: PlayerAvatarProps) {
  const prefersReducedMotion = useReducedMotion();
  const avatar = resolveAvatar(avatarId, name, role);
  const [imgFailed, setImgFailed] = useState(false);

  useEffect(() => {
    setImgFailed(false);
  }, [avatar.imageSrc]);

  const sz = SIZE_CLASSES[size];
  const displayLabel = getAvatarLabel(avatar, locale);
  const altText = name ? `${name} · ${displayLabel}` : displayLabel;

  const targetScale = isActive ? 1.08 : isDimmed ? 0.94 : 1;
  const targetOpacity = isDimmed ? 0.52 : connected ? 1 : 0.65;

  return (
    <motion.div
      initial={false}
      animate={{
        scale: prefersReducedMotion ? 1 : targetScale,
        opacity: targetOpacity,
      }}
      transition={
        prefersReducedMotion
          ? { duration: 0 }
          : { type: 'spring', stiffness: 360, damping: 28, mass: 0.7 }
      }
      className={`relative shrink-0 select-none ${className}`}
    >
      {/* Subtle outer spotlight ring when active */}
      {isActive && (
        <motion.span
          aria-hidden="true"
          initial={prefersReducedMotion ? { opacity: 0.9 } : { opacity: 0.55, scale: 0.92 }}
          animate={
            prefersReducedMotion
              ? { opacity: 0.95 }
              : { opacity: [0.65, 1, 0.65], scale: [0.99, 1.04, 0.99] }
          }
          transition={
            prefersReducedMotion
              ? { duration: 0 }
              : { duration: 1.8, repeat: Infinity, ease: 'easeInOut' }
          }
          className="pointer-events-none absolute -inset-1 rounded-[18px] border-2 border-amber-300/90 shadow-[0_0_20px_rgba(252,211,77,0.45)]"
        />
      )}

      <div
        className={`relative overflow-hidden border-2 bg-gradient-to-br shadow-md ${sz.frame} ${avatar.fallbackGradientClass} ${
          isActive
            ? 'border-amber-300 ring-2 ring-amber-300/50'
            : `${avatar.accentBorderClass} ring-1 ring-black/20`
        }`}
      >
        {!imgFailed ? (
          <img
            src={avatar.imageSrc}
            alt={altText}
            referrerPolicy="no-referrer"
            onError={() => setImgFailed(true)}
            className={`h-full w-full object-cover ${!connected ? 'grayscale-[45%]' : ''}`}
            draggable={false}
          />
        ) : (
          <div
            role="img"
            aria-label={altText}
            className={`flex h-full w-full flex-col items-center justify-center text-white/95 ${sz.text}`}
          >
            {role === 'dealer' ? (
              <Crown className={sz.icon} aria-hidden="true" />
            ) : (
              <UserRound className={sz.icon} aria-hidden="true" />
            )}
            <span className="mt-0.5 font-mono text-[10px] font-bold tracking-wider">
              {avatar.initials}
            </span>
          </div>
        )}
      </div>

      {isDealerBadge && (
        <span
          aria-hidden="true"
          className={`absolute flex items-center justify-center rounded-full border border-amber-200 bg-amber-500 text-slate-950 shadow-sm ${sz.badge}`}
        >
          <Crown className="h-2.5 w-2.5" />
        </span>
      )}

      {showOnlineDot && (
        <span
          aria-hidden="true"
          className={`absolute rounded-full border-2 border-emerald-950 ${sz.dot} ${
            connected ? 'bg-emerald-400' : 'bg-rose-400'
          }`}
        />
      )}
    </motion.div>
  );
}
