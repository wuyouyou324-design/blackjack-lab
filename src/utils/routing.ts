export type LabTab =
  | 'play'
  | 'multiplayer'
  | 'rules'
  | 'nextMove'
  | 'decisionModel'
  | 'montecarlo'
  | 'spot'
  | 'strategy'
  | 'aiBenchmark'
  | 'modelLab';

export const VALID_LAB_TABS: readonly LabTab[] = [
  'play',
  'multiplayer',
  'rules',
  'nextMove',
  'decisionModel',
  'montecarlo',
  'spot',
  'strategy',
  'aiBenchmark',
  'modelLab',
];

export const MODEL_LAB_SUB_TABS = [
  'explorer',
  'architecture',
  'parameters',
  'training',
  'checkpoints',
  'performance',
] as const;

export type ModelLabSubTab = (typeof MODEL_LAB_TABS_SUB)[number];
const MODEL_LAB_TABS_SUB = MODEL_LAB_SUB_TABS;

export interface ParsedLabRoute {
  tab: LabTab | null;
  modelId: string | null;
  subTab: ModelLabSubTab | null;
}

const SAFE_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;

export function isValidLabTab(value: string | null | undefined): value is LabTab {
  return Boolean(value && (VALID_LAB_TABS as readonly string[]).includes(value));
}

export function isValidModelLabSubTab(value: string | null | undefined): value is ModelLabSubTab {
  return Boolean(value && (MODEL_LAB_SUB_TABS as readonly string[]).includes(value));
}

export function sanitizeRouteModelId(value: string | null | undefined): string | null {
  if (!value) return null;
  const trimmed = value.trim();
  if (!SAFE_ID_PATTERN.test(trimmed) || trimmed.includes('..')) {
    return null;
  }
  return trimmed;
}

/**
 * Parse `?tab=...&model=...&sub=...` (falling back to `#tab=...` if present).
 * Never throws on malformed query strings.
 */
export function parseLabRoute(search: string, hash = ''): ParsedLabRoute {
  const safeSearch = search.startsWith('?') ? search.slice(1) : search;
  const params = new URLSearchParams(safeSearch);

  let rawTab = params.get('tab');
  let rawModel = params.get('model');
  let rawSub = params.get('sub');

  if (!rawTab && hash) {
    const cleanHash = hash.replace(/^#/, '');
    if (isValidLabTab(cleanHash)) {
      rawTab = cleanHash;
    } else if (cleanHash.includes('=')) {
      const hashParams = new URLSearchParams(cleanHash);
      rawTab = hashParams.get('tab');
      if (!rawModel) rawModel = hashParams.get('model');
      if (!rawSub) rawSub = hashParams.get('sub');
    }
  }

  return {
    tab: isValidLabTab(rawTab) ? rawTab : null,
    modelId: sanitizeRouteModelId(rawModel),
    subTab: isValidModelLabSubTab(rawSub) ? rawSub : null,
  };
}

/**
 * Build a clean relative URL preserving unrelated query parameters (e.g. room codes).
 */
export function buildLabUrl(
  pathname: string,
  currentSearch: string,
  route: {
    tab: LabTab;
    modelId?: string | null;
    subTab?: ModelLabSubTab | null;
  },
): string {
  const safeSearch = currentSearch.startsWith('?') ? currentSearch.slice(1) : currentSearch;
  const params = new URLSearchParams(safeSearch);

  if (route.tab === 'play') {
    params.delete('tab');
  } else {
    params.set('tab', route.tab);
  }

  if (route.tab === 'modelLab') {
    if (route.subTab && route.subTab !== 'explorer') {
      params.set('sub', route.subTab);
    } else {
      params.delete('sub');
    }
    const cleanModel = sanitizeRouteModelId(route.modelId);
    if (cleanModel) {
      params.set('model', cleanModel);
    } else if (route.modelId === null) {
      params.delete('model');
    }
  } else {
    params.delete('sub');
    params.delete('model');
  }

  const qs = params.toString();
  const normalizedPath = pathname || '/';
  return qs ? `${normalizedPath}?${qs}` : normalizedPath;
}
