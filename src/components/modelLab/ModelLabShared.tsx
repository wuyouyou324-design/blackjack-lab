import type { ReactNode } from 'react';
import { AlertCircle, RefreshCw } from 'lucide-react';

export function PanelSurface({
  children,
  className = '',
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 transition-colors dark:border-[#1E352B] dark:bg-[#0D1A15] sm:p-6 ${className}`}
    >
      {children}
    </section>
  );
}

export function MetricCell({
  label,
  value,
  sub,
}: {
  label: string;
  value: string | number;
  sub?: string;
}) {
  return (
    <div className="min-w-0">
      <div className="text-xs font-medium text-[#695F53] dark:text-[#8FA59A]">{label}</div>
      <div className="mt-1 font-mono text-xl font-semibold tabular-nums tracking-tight text-[#1A1714] dark:text-[#FBF9F4]">
        {value}
      </div>
      {sub && (
        <div className="mt-0.5 text-xs text-[#695F53] dark:text-[#8FA59A] truncate">{sub}</div>
      )}
    </div>
  );
}

export function KeyValueRow({
  label,
  value,
  mono = true,
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[#E8E1D3] py-2.5 last:border-b-0 dark:border-[#1E352B]/80">
      <dt className="text-xs font-medium text-[#5F564B] dark:text-[#9CB0A6]">{label}</dt>
      <dd
        className={`text-right text-xs text-[#1A1714] dark:text-[#F3EFE6] ${
          mono ? 'font-mono tabular-nums' : 'font-medium'
        }`}
      >
        {value}
      </dd>
    </div>
  );
}

export function LoadingState({ message }: { message: string }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-6 dark:border-[#1E352B] dark:bg-[#0D1A15]"
    >
      <div className="mb-4 text-xs font-medium text-[#5F564B] dark:text-[#9CB0A6]">{message}</div>
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
        {Array.from({ length: 6 }).map((_, idx) => (
          <div key={idx} className="space-y-2">
            <div className="h-3 w-20 rounded bg-[#E8E1D3] dark:bg-[#162B22]" />
            <div className="h-6 w-14 rounded bg-[#E8E1D3] dark:bg-[#162B22]" />
          </div>
        ))}
      </div>
      <div className="mt-6 space-y-2.5">
        {Array.from({ length: 5 }).map((_, idx) => (
          <div key={idx} className="h-9 w-full rounded bg-[#E8E1D3]/70 dark:bg-[#162B22]/70" />
        ))}
      </div>
    </div>
  );
}

export function ErrorState({
  message,
  retryLabel,
  onRetry,
}: {
  message: string;
  retryLabel: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="rounded-xl border border-[#C81E2B]/35 bg-[#C81E2B]/6 p-5 text-[#7F141C] dark:border-[#F43F5E]/40 dark:bg-[#C81E2B]/15 dark:text-[#FECDD3]"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <p className="text-sm font-medium leading-relaxed">{message}</p>
        </div>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-[#C81E2B]/35 bg-[#FBF9F4] px-3.5 py-2 text-xs font-semibold text-[#7F141C] transition-colors hover:bg-[#F3EFE6] dark:border-[#F43F5E]/40 dark:bg-[#101F19] dark:text-[#FECDD3] dark:hover:bg-[#162B22] whitespace-nowrap shrink-0"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{retryLabel}</span>
          </button>
        )}
      </div>
    </div>
  );
}

export function EmptyState({ message }: { message: string }) {
  return (
    <div className="rounded-xl border border-dashed border-[#DDD5C4] bg-[#F3EFE6]/50 px-6 py-10 text-center text-sm text-[#5F564B] dark:border-[#1E352B] dark:bg-[#09130F]/50 dark:text-[#9CB0A6]">
      {message}
    </div>
  );
}

export function getChartTheme(isDark: boolean) {
  return {
    gridStroke: isDark ? '#1E352B' : '#E8E1D3',
    tickFill: isDark ? '#9CB0A6' : '#5F564B',
    labelFill: isDark ? '#E5DDD0' : '#1A1714',
    pine: isDark ? '#2D9E7A' : '#0B3D2E',
    gold: isDark ? '#EAD07A' : '#B08D23',
    crimson: isDark ? '#F43F5E' : '#C81E2B',
    slate: isDark ? '#6B8278' : '#7B7062',
    tooltipStyle: {
      backgroundColor: isDark ? '#0D1A15' : '#FBF9F4',
      borderColor: isDark ? '#1E352B' : '#DDD5C4',
      borderRadius: '8px',
      color: isDark ? '#F3EFE6' : '#1A1714',
      fontSize: '12px',
    },
  };
}
