import { useState } from 'react';
import { BarChart3, Grid3X3, Moon, SlidersHorizontal, Spade, Sun } from 'lucide-react';
import { GameTableView } from './components/GameTableView';
import { MonteCarloView } from './components/MonteCarloView';
import { SpotAnalyzerView, type SpotPreset } from './components/SpotAnalyzerView';
import { StrategyMatrixView } from './components/StrategyMatrixView';
import { PreferencesProvider, usePreferences } from './contexts/PreferencesContext';
import type { Rank } from './types/blackjack';

type LabTab = 'play' | 'montecarlo' | 'spot' | 'strategy';

function AppShell() {
  const { locale, setLocale, isDark, toggleTheme, t } = usePreferences();
  const [activeTab, setActiveTab] = useState<LabTab>('play');
  const [newTableSignal, setNewTableSignal] = useState<number>(0);
  const [runMcSignal, setRunMcSignal] = useState<number>(0);
  const [runSpotSignal, setRunSpotSignal] = useState<number>(0);
  const [spotPreset, setSpotPreset] = useState<SpotPreset | null>(null);

  const navItems: Array<{ id: LabTab; label: string; icon: typeof Spade }> = [
    { id: 'play', label: t.app.nav.play, icon: Spade },
    { id: 'montecarlo', label: t.app.nav.montecarlo, icon: BarChart3 },
    { id: 'spot', label: t.app.nav.spot, icon: SlidersHorizontal },
    { id: 'strategy', label: t.app.nav.strategy, icon: Grid3X3 },
  ];

  const handlePrimaryCta = () => {
    if (activeTab === 'play') {
      setNewTableSignal((n) => n + 1);
    } else if (activeTab === 'montecarlo') {
      setRunMcSignal((n) => n + 1);
    } else if (activeTab === 'spot') {
      setRunSpotSignal((n) => n + 1);
    } else {
      setActiveTab('play');
      setNewTableSignal((n) => n + 1);
    }
  };

  const handleInspectSpot = (card1: Rank, card2: Rank, upcard: Rank) => {
    setSpotPreset({ card1, card2, upcard, nonce: Date.now() });
    setActiveTab('spot');
  };

  const ctaLabel =
    activeTab === 'play'
      ? t.app.cta.play
      : activeTab === 'montecarlo'
        ? t.app.cta.montecarlo
        : activeTab === 'spot'
          ? t.app.cta.spot
          : t.app.cta.strategy;

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900 transition-colors dark:bg-[#090d16] dark:text-slate-100">
      <header className="border-b border-slate-200 bg-white transition-colors dark:border-slate-800 dark:bg-[#0d1320]">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-900 text-amber-300 dark:bg-emerald-800">
              <Spade className="h-4 w-4" aria-hidden="true" />
            </div>
            <div className="flex items-baseline gap-2.5">
              <span className="font-display text-lg font-bold tracking-tight text-slate-900 dark:text-slate-50 whitespace-nowrap">
                {t.app.brandName}
              </span>
              <span className="hidden text-xs font-medium text-slate-500 dark:text-slate-400 md:inline whitespace-nowrap">
                {t.app.brandSubtitle}
              </span>
            </div>
          </div>

          <nav aria-label={t.app.navAria} className="flex items-center gap-1 overflow-x-auto">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`inline-flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'bg-emerald-50 text-emerald-900 dark:bg-emerald-950/70 dark:text-emerald-300'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800/80 dark:hover:text-slate-50'
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            onClick={handlePrimaryCta}
            className="rounded-lg bg-emerald-800 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-emerald-900 dark:bg-emerald-700 dark:hover:bg-emerald-600 whitespace-nowrap shrink-0"
          >
            {ctaLabel}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
        <div className="mb-6 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-4 dark:border-slate-800">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
            {t.app.toolbar.sectionDescriptions[activeTab]}
          </p>

          <div className="flex items-center gap-2.5 shrink-0">
            <div
              role="group"
              aria-label={t.app.toolbar.languageLabel}
              className="flex items-center gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800/90"
            >
              <button
                type="button"
                onClick={() => setLocale('zh-TW')}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  locale === 'zh-TW'
                    ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                繁中
              </button>
              <button
                type="button"
                onClick={() => setLocale('en')}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  locale === 'en'
                    ? 'bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-slate-50'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                EN
              </button>
            </div>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? t.app.toolbar.switchToLight : t.app.toolbar.switchToDark}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 whitespace-nowrap shrink-0"
            >
              {isDark ? (
                <Sun className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
              ) : (
                <Moon className="h-3.5 w-3.5 text-slate-600" aria-hidden="true" />
              )}
              <span>{isDark ? t.app.toolbar.switchToLight : t.app.toolbar.switchToDark}</span>
            </button>
          </div>
        </div>

        {activeTab === 'play' && (
          <GameTableView newTableSignal={newTableSignal} onInspectSpot={handleInspectSpot} />
        )}
        {activeTab === 'montecarlo' && <MonteCarloView runSignal={runMcSignal} />}
        {activeTab === 'spot' && <SpotAnalyzerView runSignal={runSpotSignal} preset={spotPreset} />}
        {activeTab === 'strategy' && <StrategyMatrixView />}
      </main>

      <footer className="mt-12 border-t border-slate-200 bg-white py-5 transition-colors dark:border-slate-800 dark:bg-[#0d1320]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 text-xs text-slate-500 dark:text-slate-400 sm:px-6 lg:px-8">
          <span>{t.app.footerLeft}</span>
          <span className="font-mono">{t.app.footerRight}</span>
        </div>
      </footer>
    </div>
  );
}

export default function App() {
  return (
    <PreferencesProvider>
      <AppShell />
    </PreferencesProvider>
  );
}
