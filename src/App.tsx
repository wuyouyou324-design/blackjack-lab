import { useEffect, useState } from 'react';
import {
  BarChart3,
  Bot,
  Calculator,
  Compass,
  Grid3X3,
  MoreHorizontal,
  Moon,
  SlidersHorizontal,
  Spade,
  Sun,
  X,
} from 'lucide-react';
import { AIComparisonView } from './components/AIComparisonView';
import { DecisionModelView } from './components/DecisionModelView';
import { GameTableView } from './components/GameTableView';
import { MonteCarloView } from './components/MonteCarloView';
import { NextMoveAdvisorView } from './components/NextMoveAdvisorView';
import { SpotAnalyzerView, type SpotPreset } from './components/SpotAnalyzerView';
import { StrategyMatrixView } from './components/StrategyMatrixView';
import { PreferencesProvider, usePreferences } from './contexts/PreferencesContext';
import type { Rank } from './types/blackjack';

type LabTab = 'play' | 'nextMove' | 'decisionModel' | 'montecarlo' | 'spot' | 'strategy' | 'aiBenchmark';

const MORE_TABS: readonly LabTab[] = ['decisionModel', 'spot', 'aiBenchmark'];

function AppShell() {
  const { locale, setLocale, isDark, toggleTheme, t } = usePreferences();
  const [activeTab, setActiveTab] = useState<LabTab>('play');
  const [mobileMoreOpen, setMobileMoreOpen] = useState<boolean>(false);
  const [newTableSignal, setNewTableSignal] = useState<number>(0);
  const [randomNextMoveSignal, setRandomNextMoveSignal] = useState<number>(0);
  const [runDecisionSignal, setRunDecisionSignal] = useState<number>(0);
  const [runMcSignal, setRunMcSignal] = useState<number>(0);
  const [runSpotSignal, setRunSpotSignal] = useState<number>(0);
  const [runAiBenchSignal, setRunAiBenchSignal] = useState<number>(0);
  const [spotPreset, setSpotPreset] = useState<SpotPreset | null>(null);

  useEffect(() => {
    if (!mobileMoreOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMobileMoreOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileMoreOpen]);

  const navItems: Array<{ id: LabTab; label: string; icon: typeof Spade }> = [
    { id: 'play', label: t.app.nav.play, icon: Spade },
    { id: 'nextMove', label: t.app.nav.nextMove, icon: Compass },
    { id: 'decisionModel', label: t.app.nav.decisionModel, icon: Calculator },
    { id: 'montecarlo', label: t.app.nav.montecarlo, icon: BarChart3 },
    { id: 'spot', label: t.app.nav.spot, icon: SlidersHorizontal },
    { id: 'strategy', label: t.app.nav.strategy, icon: Grid3X3 },
    { id: 'aiBenchmark', label: t.app.nav.aiBenchmark, icon: Bot },
  ];

  const mobilePrimaryTabs: Array<{ id: LabTab; label: string; icon: typeof Spade }> = [
    { id: 'play', label: t.app.mobileNav.play, icon: Spade },
    { id: 'nextMove', label: t.app.mobileNav.nextMove, icon: Compass },
    { id: 'strategy', label: t.app.mobileNav.strategy, icon: Grid3X3 },
    { id: 'montecarlo', label: t.app.mobileNav.montecarlo, icon: BarChart3 },
  ];

  const mobileSecondaryTabs: Array<{ id: LabTab; label: string; desc: string; icon: typeof Spade }> = [
    {
      id: 'decisionModel',
      label: t.app.nav.decisionModel,
      desc: t.app.toolbar.sectionDescriptions.decisionModel,
      icon: Calculator,
    },
    {
      id: 'spot',
      label: t.app.nav.spot,
      desc: t.app.toolbar.sectionDescriptions.spot,
      icon: SlidersHorizontal,
    },
    {
      id: 'aiBenchmark',
      label: t.app.nav.aiBenchmark,
      desc: t.app.toolbar.sectionDescriptions.aiBenchmark,
      icon: Bot,
    },
  ];

  const handleSelectTab = (tab: LabTab) => {
    setActiveTab(tab);
    setMobileMoreOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handlePrimaryCta = () => {
    if (activeTab === 'play') {
      setNewTableSignal((n) => n + 1);
    } else if (activeTab === 'nextMove') {
      setRandomNextMoveSignal((n) => n + 1);
    } else if (activeTab === 'decisionModel') {
      setRunDecisionSignal((n) => n + 1);
    } else if (activeTab === 'montecarlo') {
      setRunMcSignal((n) => n + 1);
    } else if (activeTab === 'spot') {
      setRunSpotSignal((n) => n + 1);
    } else if (activeTab === 'aiBenchmark') {
      setRunAiBenchSignal((n) => n + 1);
    } else {
      setActiveTab('play');
      setNewTableSignal((n) => n + 1);
    }
  };

  const handleInspectSpot = (card1: Rank, card2: Rank, upcard: Rank) => {
    setSpotPreset({ card1, card2, upcard, nonce: Date.now() });
    setActiveTab('spot');
    setMobileMoreOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const ctaLabel =
    activeTab === 'play'
      ? t.app.cta.play
      : activeTab === 'nextMove'
        ? t.app.cta.nextMove
        : activeTab === 'decisionModel'
          ? t.app.cta.decisionModel
          : activeTab === 'montecarlo'
            ? t.app.cta.montecarlo
            : activeTab === 'spot'
              ? t.app.cta.spot
              : activeTab === 'aiBenchmark'
                ? t.app.cta.aiBenchmark
                : t.app.cta.strategy;

  const isMoreTabActive = MORE_TABS.includes(activeTab);

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900 transition-colors dark:bg-[#090d16] dark:text-slate-100">
      <header className="border-b border-slate-200 bg-white transition-colors dark:border-slate-800 dark:bg-[#0d1320]">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:h-16 lg:px-8">
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-900 text-amber-300 dark:bg-emerald-800">
              <Spade className="h-4 w-4" aria-hidden="true" />
            </div>
            <div className="flex items-baseline gap-2.5">
              <span className="font-display text-base font-bold tracking-tight text-slate-900 dark:text-slate-50 sm:text-lg whitespace-nowrap">
                {t.app.brandName}
              </span>
              <span className="hidden text-xs font-medium text-slate-500 dark:text-slate-400 2xl:inline whitespace-nowrap">
                {t.app.brandSubtitle}
              </span>
            </div>
          </div>

          <nav aria-label={t.app.navAria} className="hidden lg:flex items-center gap-1 overflow-x-auto no-scrollbar">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleSelectTab(item.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-2 text-xs xl:text-sm xl:px-3 font-medium transition-colors whitespace-nowrap shrink-0 ${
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
            className="min-h-[40px] rounded-lg bg-emerald-800 px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-emerald-900 active:scale-[0.98] dark:bg-emerald-700 dark:hover:bg-emerald-600 sm:px-4 sm:text-sm whitespace-nowrap shrink-0"
          >
            {ctaLabel}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-4 sm:px-6 sm:py-6 lg:px-8">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3.5 dark:border-slate-800 sm:mb-6 sm:pb-4">
          <p className="text-xs font-medium leading-relaxed text-slate-500 dark:text-slate-400">
            {t.app.toolbar.sectionDescriptions[activeTab]}
          </p>

          <div className="flex items-center gap-2 shrink-0">
            <div
              role="group"
              aria-label={t.app.toolbar.languageLabel}
              className="flex items-center gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800/90"
            >
              <button
                type="button"
                onClick={() => setLocale('zh-TW')}
                className={`min-h-[34px] rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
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
                className={`min-h-[34px] rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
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
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 whitespace-nowrap shrink-0"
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
        {activeTab === 'nextMove' && <NextMoveAdvisorView randomSignal={randomNextMoveSignal} />}
        {activeTab === 'decisionModel' && <DecisionModelView runSignal={runDecisionSignal} />}
        {activeTab === 'montecarlo' && <MonteCarloView runSignal={runMcSignal} />}
        {activeTab === 'spot' && <SpotAnalyzerView runSignal={runSpotSignal} preset={spotPreset} />}
        {activeTab === 'strategy' && <StrategyMatrixView />}
        {activeTab === 'aiBenchmark' && <AIComparisonView runSignal={runAiBenchSignal} />}
      </main>

      <footer className="mt-10 border-t border-slate-200 bg-white pt-5 pb-24 transition-colors dark:border-slate-800 dark:bg-[#0d1320] lg:mt-12 lg:pb-5">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 text-xs text-slate-500 dark:text-slate-400 sm:px-6 lg:px-8">
          <span>{t.app.footerLeft}</span>
          <span className="hidden font-mono sm:inline">{t.app.footerRight}</span>
        </div>
      </footer>

      {/* Mobile More Tools Bottom Sheet */}
      {mobileMoreOpen && (
        <div
          className="fixed inset-0 z-50 flex items-end bg-black/50 backdrop-blur-xs lg:hidden"
          onClick={() => setMobileMoreOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label={t.app.mobileNav.moreTitle}
        >
          <div
            className="w-full rounded-t-3xl border-t border-slate-200 bg-white px-4 pt-3 pb-[calc(1.25rem+env(safe-area-inset-bottom))] shadow-2xl dark:border-slate-800 dark:bg-slate-900"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mx-auto mb-3 h-1.5 w-10 rounded-full bg-slate-300 dark:bg-slate-700" />
            <div className="mb-3 flex items-center justify-between">
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-50">
                {t.app.mobileNav.moreTitle}
              </h2>
              <button
                type="button"
                onClick={() => setMobileMoreOpen(false)}
                aria-label={t.app.mobileNav.close}
                className="flex min-h-[40px] min-w-[40px] items-center justify-center rounded-lg text-slate-500 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100"
              >
                <X className="h-5 w-5" aria-hidden="true" />
              </button>
            </div>

            <div className="flex flex-col gap-2">
              {mobileSecondaryTabs.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelectTab(item.id)}
                    className={`flex min-h-[56px] w-full items-center gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-colors ${
                      active
                        ? 'border-emerald-300 bg-emerald-50 text-emerald-950 dark:border-emerald-700/70 dark:bg-emerald-950/40 dark:text-emerald-200'
                        : 'border-slate-200 bg-slate-50/70 text-slate-800 hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-800/50 dark:text-slate-100'
                    }`}
                  >
                    <div
                      className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
                        active
                          ? 'bg-emerald-800 text-white dark:bg-emerald-600'
                          : 'bg-white text-slate-600 dark:bg-slate-900 dark:text-slate-300'
                      }`}
                    >
                      <Icon className="h-4 w-4" aria-hidden="true" />
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="text-sm font-semibold">{item.label}</div>
                      <div className="truncate text-xs text-slate-500 dark:text-slate-400">
                        {item.desc}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Mobile Fixed Bottom Tab Bar */}
      <nav
        aria-label={t.app.navAria}
        className="fixed inset-x-0 bottom-0 z-40 border-t border-slate-200 bg-white/95 pb-[env(safe-area-inset-bottom)] backdrop-blur-md dark:border-slate-800 dark:bg-[#0d1320]/95 lg:hidden"
      >
        <div className="grid h-16 grid-cols-5 items-center">
          {mobilePrimaryTabs.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id && !mobileMoreOpen;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelectTab(item.id)}
                className={`flex h-full flex-col items-center justify-center gap-1 px-1 transition-colors ${
                  active
                    ? 'text-emerald-800 dark:text-emerald-400'
                    : 'text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                }`}
              >
                <Icon className="h-5 w-5 shrink-0" aria-hidden="true" />
                <span className="text-[11px] font-medium leading-none tracking-tight whitespace-nowrap">
                  {item.label}
                </span>
              </button>
            );
          })}

          <button
            type="button"
            onClick={() => setMobileMoreOpen((v) => !v)}
            aria-expanded={mobileMoreOpen}
            className={`flex h-full flex-col items-center justify-center gap-1 px-1 transition-colors ${
              isMoreTabActive || mobileMoreOpen
                ? 'text-emerald-800 dark:text-emerald-400'
                : 'text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
            }`}
          >
            <MoreHorizontal className="h-5 w-5 shrink-0" aria-hidden="true" />
            <span className="text-[11px] font-medium leading-none tracking-tight whitespace-nowrap">
              {t.app.mobileNav.more}
            </span>
          </button>
        </div>
      </nav>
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
