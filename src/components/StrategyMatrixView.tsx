import { useEffect, useState } from 'react';
import { fetchStrategyMatrix } from '../api/client';
import { usePreferences } from '../contexts/PreferencesContext';
import type { StrategyMatrixResponse } from '../types/blackjack';

function cellToneClass(code: string): string {
  switch (code) {
    case 'H':
      return 'bg-sky-50 text-sky-900 border-sky-200 dark:bg-sky-950/60 dark:text-sky-200 dark:border-sky-800/70';
    case 'S':
      return 'bg-slate-900 text-white border-slate-900 dark:bg-slate-200 dark:text-slate-950 dark:border-slate-300';
    case 'D':
    case 'Ds':
      return 'bg-amber-100 text-amber-950 border-[#D4AF37] dark:bg-amber-950/70 dark:text-amber-200 dark:border-amber-700/70';
    case 'P':
      return 'bg-emerald-100 text-emerald-950 border-emerald-300 dark:bg-emerald-950/70 dark:text-emerald-200 dark:border-emerald-700/70';
    default:
      return 'bg-[#E8E1D3] text-slate-800 border-[#DDD5C4] dark:bg-[#142720] dark:text-slate-200 dark:border-[#264236]';
  }
}

function MatrixTable({
  title,
  upcards,
  grid,
  handColLabel,
}: {
  title: string;
  upcards: string[];
  grid: Record<string, Record<string, string>>;
  handColLabel: string;
}) {
  return (
    <div className="min-w-0 rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:p-6 dark:border-[#1E352B] dark:bg-[#0B1612]">
      <h3 className="mb-3 font-display text-base font-semibold text-slate-900 sm:mb-4 dark:text-slate-50">
        {title}
      </h3>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse font-mono text-xs">
          <thead>
            <tr>
              <th className="sticky left-0 z-10 border border-[#DDD5C4] bg-[#F3EFE6] px-3 py-2 text-left font-semibold text-slate-700 shadow-[2px_0_6px_-2px_rgba(0,0,0,0.08)] dark:border-[#264236] dark:bg-[#142720] dark:text-slate-200 dark:shadow-[2px_0_6px_-2px_rgba(0,0,0,0.35)]">
                {handColLabel}
              </th>
              {upcards.map((up) => (
                <th
                  key={up}
                  className="border border-[#DDD5C4] bg-[#F3EFE6] px-2.5 py-2 text-center font-semibold text-slate-700 dark:border-[#264236] dark:bg-[#142720] dark:text-slate-200"
                >
                  {up}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(grid).map(([handLabel, actions]) => (
              <tr key={handLabel}>
                <td className="sticky left-0 z-10 border border-[#DDD5C4] bg-[#FBF9F4] px-3 py-1.5 font-semibold text-slate-800 shadow-[2px_0_6px_-2px_rgba(0,0,0,0.08)] dark:border-[#264236] dark:bg-[#0B1612] dark:text-slate-100 dark:shadow-[2px_0_6px_-2px_rgba(0,0,0,0.35)] whitespace-nowrap">
                  {handLabel}
                </td>
                {upcards.map((up) => {
                  const code = actions[up] ?? '';
                  return (
                    <td
                      key={up}
                      className={`border px-2.5 py-1.5 text-center font-bold ${cellToneClass(code)}`}
                    >
                      {code}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function StrategyMatrixView() {
  const { t } = usePreferences();
  const [standOnSoft17, setStandOnSoft17] = useState<boolean>(true);
  const [allowDas, setAllowDas] = useState<boolean>(true);
  const [matrix, setMatrix] = useState<StrategyMatrixResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchStrategyMatrix(standOnSoft17, allowDas)
      .then((res) => {
        if (active) {
          setMatrix(res);
          setError(null);
        }
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : t.strategy.errors.loadFailed);
        }
      });
    return () => {
      active = false;
    };
  }, [allowDas, standOnSoft17, t.strategy.errors.loadFailed]);

  return (
    <div className="flex min-w-0 flex-col gap-6">
      <div className="flex flex-col gap-4 rounded-xl border border-[#DDD5C4] bg-[#FBF9F4] p-4 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between sm:p-6 dark:border-[#1E352B] dark:bg-[#0B1612]">
        <div className="min-w-0">
          <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-50">
            {t.strategy.title}
          </h2>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            {t.strategy.subtitle}
          </p>
        </div>

        <div className="flex w-full flex-col gap-2.5 sm:w-auto sm:flex-row sm:flex-wrap sm:items-center sm:gap-3">
          <div className="grid w-full grid-cols-2 gap-1 rounded-lg bg-[#E8E1D3] p-1 sm:flex sm:w-auto dark:bg-slate-800/90">
            <button
              type="button"
              onClick={() => setStandOnSoft17(true)}
              className={`min-h-[40px] rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors sm:px-3 whitespace-nowrap ${
                standOnSoft17
                  ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              {t.strategy.s17Btn}
            </button>
            <button
              type="button"
              onClick={() => setStandOnSoft17(false)}
              className={`min-h-[40px] rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors sm:px-3 whitespace-nowrap ${
                !standOnSoft17
                  ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              {t.strategy.h17Btn}
            </button>
          </div>

          <div className="grid w-full grid-cols-2 gap-1 rounded-lg bg-[#E8E1D3] p-1 sm:flex sm:w-auto dark:bg-slate-800/90">
            <button
              type="button"
              onClick={() => setAllowDas(true)}
              className={`min-h-[40px] rounded-md px-2 py-1.5 text-xs font-medium transition-colors sm:px-3 whitespace-nowrap ${
                allowDas
                  ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              {t.strategy.dasOn}
            </button>
            <button
              type="button"
              onClick={() => setAllowDas(false)}
              className={`min-h-[40px] rounded-md px-2 py-1.5 text-xs font-medium transition-colors sm:px-3 whitespace-nowrap ${
                !allowDas
                  ? 'bg-[#FBF9F4] text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              {t.strategy.dasOff}
            </button>
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-4 px-1 font-mono text-xs text-slate-700 dark:text-slate-300">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3.5 w-3.5 rounded border border-sky-200 bg-sky-50 dark:border-sky-800 dark:bg-sky-950" />
          {t.strategy.legend.H}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3.5 w-3.5 rounded border border-slate-900 bg-slate-900 dark:border-slate-300 dark:bg-slate-200" />
          {t.strategy.legend.S}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3.5 w-3.5 rounded border border-[#D4AF37] bg-amber-100 dark:border-amber-700 dark:bg-amber-950" />
          {t.strategy.legend.D}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3.5 w-3.5 rounded border border-[#D4AF37] bg-amber-100 dark:border-amber-700 dark:bg-amber-950" />
          {t.strategy.legend.Ds}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3.5 w-3.5 rounded border border-emerald-300 bg-emerald-100 dark:border-emerald-700 dark:bg-emerald-950" />
          {t.strategy.legend.P}
        </span>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900/60 dark:bg-red-950/50 dark:text-rose-200"
        >
          {error}
        </div>
      )}

      {matrix && (
        <div className="flex flex-col gap-6">
          <MatrixTable
            title={t.strategy.sections.hard}
            upcards={matrix.dealer_upcards}
            grid={matrix.hard}
            handColLabel={t.strategy.handCol}
          />
          <MatrixTable
            title={t.strategy.sections.soft}
            upcards={matrix.dealer_upcards}
            grid={matrix.soft}
            handColLabel={t.strategy.handCol}
          />
          <MatrixTable
            title={t.strategy.sections.pair}
            upcards={matrix.dealer_upcards}
            grid={matrix.pairs}
            handColLabel={t.strategy.handCol}
          />
        </div>
      )}
    </div>
  );
}
