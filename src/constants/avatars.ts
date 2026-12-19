import type { RoomRole } from '../types/blackjack';

export type AvatarId =
  | 'ace_fox'
  | 'jade_cat'
  | 'amber_owl'
  | 'cobalt_shiba'
  | 'ruby_rabbit'
  | 'dealer_raven';

export interface AvatarDefinition {
  id: AvatarId;
  labelZh: string;
  labelEn: string;
  imageSrc: string;
  accentRingClass: string;
  accentBorderClass: string;
  accentTextClass: string;
  heroSlashClass: string;
  fallbackGradientClass: string;
  initials: string;
}

export const DEFAULT_AVATAR_ID: AvatarId = 'ace_fox';
export const DEFAULT_DEALER_AVATAR_ID: AvatarId = 'dealer_raven';

export const PLAYER_AVATAR_IDS: readonly AvatarId[] = [
  'ace_fox',
  'jade_cat',
  'amber_owl',
  'cobalt_shiba',
  'ruby_rabbit',
] as const;

export const AVATAR_MAP: Record<AvatarId, AvatarDefinition> = {
  ace_fox: {
    id: 'ace_fox',
    labelZh: '黑桃赤狐',
    labelEn: 'Ace Fox',
    imageSrc: '/src/assets/images/avatar_ace_fox_1797655659727.jpg',
    accentRingClass: 'ring-amber-300/90',
    accentBorderClass: 'border-rose-400/75',
    accentTextClass: 'text-amber-300',
    heroSlashClass: 'from-rose-600/35 via-amber-500/15 to-transparent',
    fallbackGradientClass: 'from-rose-700 via-rose-900 to-amber-950',
    initials: 'AF',
  },
  jade_cat: {
    id: 'jade_cat',
    labelZh: '翡翠花貓',
    labelEn: 'Jade Cat',
    imageSrc: '/src/assets/images/avatar_jade_cat_1797655660733.jpg',
    accentRingClass: 'ring-emerald-300/90',
    accentBorderClass: 'border-emerald-400/75',
    accentTextClass: 'text-emerald-300',
    heroSlashClass: 'from-emerald-500/35 via-teal-500/15 to-transparent',
    fallbackGradientClass: 'from-emerald-600 via-emerald-900 to-slate-950',
    initials: 'JC',
  },
  amber_owl: {
    id: 'amber_owl',
    labelZh: '琥珀夜梟',
    labelEn: 'Amber Owl',
    imageSrc: '/src/assets/images/avatar_amber_owl_1797655661204.jpg',
    accentRingClass: 'ring-amber-300/90',
    accentBorderClass: 'border-amber-400/80',
    accentTextClass: 'text-amber-200',
    heroSlashClass: 'from-amber-500/35 via-orange-600/15 to-transparent',
    fallbackGradientClass: 'from-amber-600 via-amber-900 to-slate-950',
    initials: 'AO',
  },
  cobalt_shiba: {
    id: 'cobalt_shiba',
    labelZh: '鈷藍柴犬',
    labelEn: 'Cobalt Shiba',
    imageSrc: '/src/assets/images/avatar_cobalt_shiba_1797655661606.jpg',
    accentRingClass: 'ring-sky-300/90',
    accentBorderClass: 'border-sky-400/75',
    accentTextClass: 'text-sky-300',
    heroSlashClass: 'from-sky-500/35 via-blue-600/15 to-transparent',
    fallbackGradientClass: 'from-sky-600 via-blue-900 to-slate-950',
    initials: 'CS',
  },
  ruby_rabbit: {
    id: 'ruby_rabbit',
    labelZh: '紅寶白兔',
    labelEn: 'Ruby Rabbit',
    imageSrc: '/src/assets/images/avatar_ruby_rabbit_1797655660928.jpg',
    accentRingClass: 'ring-pink-300/90',
    accentBorderClass: 'border-pink-400/75',
    accentTextClass: 'text-pink-200',
    heroSlashClass: 'from-pink-600/35 via-rose-500/15 to-transparent',
    fallbackGradientClass: 'from-pink-700 via-rose-950 to-slate-950',
    initials: 'RR',
  },
  dealer_raven: {
    id: 'dealer_raven',
    labelZh: '烏鴉莊家',
    labelEn: 'Dealer Raven',
    imageSrc: '/src/assets/images/avatar_dealer_raven_1797655662249.jpg',
    accentRingClass: 'ring-amber-300/95',
    accentBorderClass: 'border-amber-300/80',
    accentTextClass: 'text-amber-300',
    heroSlashClass: 'from-amber-400/30 via-emerald-500/20 to-transparent',
    fallbackGradientClass: 'from-slate-800 via-emerald-950 to-amber-950',
    initials: 'DR',
  },
};

export const AVATAR_OPTIONS: readonly AvatarDefinition[] = [
  AVATAR_MAP.ace_fox,
  AVATAR_MAP.jade_cat,
  AVATAR_MAP.amber_owl,
  AVATAR_MAP.cobalt_shiba,
  AVATAR_MAP.ruby_rabbit,
  AVATAR_MAP.dealer_raven,
] as const;

export const PLAYER_AVATAR_OPTIONS: readonly AvatarDefinition[] = [
  AVATAR_MAP.ace_fox,
  AVATAR_MAP.jade_cat,
  AVATAR_MAP.amber_owl,
  AVATAR_MAP.cobalt_shiba,
  AVATAR_MAP.ruby_rabbit,
] as const;

export function isValidAvatarId(value: unknown): value is AvatarId {
  return typeof value === 'string' && Object.prototype.hasOwnProperty.call(AVATAR_MAP, value.trim().toLowerCase());
}

/**
 * Deterministic FNV-1a 32-bit hash over UTF-8 bytes so client preview, server fallback,
 * and error recovery always produce the exact same avatar for a given name & role.
 */
export function getDefaultAvatarForName(name: string, role: RoomRole = 'player'): AvatarId {
  if (role === 'dealer') {
    return DEFAULT_DEALER_AVATAR_ID;
  }
  const normalized = name.trim().toLowerCase();
  if (!normalized) {
    return DEFAULT_AVATAR_ID;
  }
  const bytes = new TextEncoder().encode(normalized);
  let h = 2166136261;
  for (let i = 0; i < bytes.length; i += 1) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619) >>> 0;
  }
  return PLAYER_AVATAR_IDS[h % PLAYER_AVATAR_IDS.length];
}

export function resolveAvatar(
  avatarId: string | null | undefined,
  name: string = '',
  role: RoomRole = 'player',
): AvatarDefinition {
  if (typeof avatarId === 'string') {
    const cleaned = avatarId.trim().toLowerCase();
    if (Object.prototype.hasOwnProperty.call(AVATAR_MAP, cleaned)) {
      return AVATAR_MAP[cleaned as AvatarId];
    }
  }
  return AVATAR_MAP[getDefaultAvatarForName(name, role)];
}

export function getAvatarLabel(avatar: AvatarDefinition, locale: 'zh-TW' | 'en'): string {
  return locale === 'en' ? avatar.labelEn : avatar.labelZh;
}

const MP_AVATARS_BY_NAME_KEY = 'blackjack_lab_mp_avatars_by_name_v1';

function readAvatarMap(): Record<string, AvatarId> {
  try {
    const raw = window.localStorage.getItem(MP_AVATARS_BY_NAME_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    const sanitized: Record<string, AvatarId> = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (isValidAvatarId(v)) {
        sanitized[k.trim().toLowerCase()] = v.trim().toLowerCase() as AvatarId;
      }
    }
    return sanitized;
  } catch {
    return {};
  }
}

export function loadAvatarForName(name: string): AvatarId | null {
  const normalized = name.trim().toLowerCase();
  if (!normalized) return null;
  const map = readAvatarMap();
  return map[normalized] ?? null;
}

export function saveAvatarForName(name: string, avatarId: AvatarId): void {
  const normalized = name.trim().toLowerCase();
  if (!normalized || !isValidAvatarId(avatarId)) return;
  try {
    const map = readAvatarMap();
    map[normalized] = avatarId;
    window.localStorage.setItem(MP_AVATARS_BY_NAME_KEY, JSON.stringify(map));
  } catch {
    // Ignore storage unavailability
  }
}
