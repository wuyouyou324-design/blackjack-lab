export function formatBytes(bytes: number | null | undefined, fallback = '—'): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes) || bytes < 0) {
    return fallback;
  }
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatNum(
  value: number | null | undefined,
  digits = 4,
  fallback = '—',
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  return value.toFixed(digits);
}

export function formatSigned(
  value: number | null | undefined,
  digits = 4,
  fallback = '—',
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  const prefix = value > 0 ? '+' : '';
  return `${prefix}${value.toFixed(digits)}`;
}

export function formatPct(
  value: number | null | undefined,
  digits = 1,
  fallback = '—',
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatDuration(
  seconds: number | null | undefined,
  fallback = '—',
): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return fallback;
  }
  if (seconds < 1) return `${(seconds * 1000).toFixed(0)} ms`;
  if (seconds < 60) return `${seconds.toFixed(2)} s`;
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return `${m}m ${s.toFixed(0)}s`;
}

export function formatTimestamp(iso: string | null | undefined, fallback = '—'): string {
  if (!iso) return fallback;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().replace('T', ' ').slice(0, 19);
}

export function formatValueOrMissing(
  value: string | number | boolean | null | undefined,
  missingLabel: string,
): string {
  if (value === null || value === undefined || value === '') return missingLabel;
  if (typeof value === 'boolean') return value ? 'Yes' : 'No';
  return String(value);
}

export function computeTotalPages(total: number, pageSize: number): number {
  if (pageSize <= 0 || total <= 0) return 1;
  return Math.max(1, Math.ceil(total / pageSize));
}

export function formatShape(shape: number[] | null | undefined): string {
  if (!shape || shape.length === 0) return '—';
  return `[${shape.join(' × ')}]`;
}

export function buildCiBounds(
  low: number | null | undefined,
  high: number | null | undefined,
  digits = 4,
): string {
  if (low === null || low === undefined || high === null || high === undefined) return '—';
  if (!Number.isFinite(low) || !Number.isFinite(high)) return '—';
  return `[${low.toFixed(digits)}, ${high.toFixed(digits)}]`;
}
