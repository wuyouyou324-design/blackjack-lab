import { useEffect, useState } from 'react';
import {
  BarChart3,
  BookOpen,
  Bot,
  Calculator,
  Compass,
  FlaskConical,
  Grid3X3,
  Lock,
  Menu,
  Moon,
  SlidersHorizontal,
  Spade,
  Sun,
  Users,
  X,
} from 'lucide-react';
import { AIComparisonView } from './components/AIComparisonView';
import { DecisionModelView } from './components/DecisionModelView';
import { GameTableView } from './components/GameTableView';
import { MonteCarloView } from './components/MonteCarloView';
import { ModelLabView } from './components/modelLab/ModelLabView';
import {
  hasSavedMultiplayerSession,
  MP_SESSION_STORAGE_KEY,
  MultiplayerRoomView,
} from './components/MultiplayerRoomView';
import { NextMoveAdvisorView } from './components/NextMoveAdvisorView';
import { RulesGuideView } from './components/RulesGuideView';
import { SpotAnalyzerView, type SpotPreset } from './components/SpotAnalyzerView';
import { StrategyMatrixView } from './components/StrategyMatrixView';
import { PreferencesProvider, usePreferences } from './contexts/PreferencesContext';
import type { Rank } from './types/blackjack';

type LabTab =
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

const DRAWER_SECONDARY_TABS: readonly LabTab[] = [
  'decisionModel',
  'montecarlo',
  'spot',
  'aiBenchmark',
  'modelLab',
];

const ACTIVE_TAB_STORAGE_KEY = 'blackjack_lab_active_tab_v1';
const VALID_LAB_TABS: readonly LabTab[] = [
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

function loadInitialActiveTab(): LabTab {
  try {
    const saved = window.sessionStorage.getItem(ACTIVE_TAB_STORAGE_KEY);
    if (saved && (VALID_LAB_TABS as readonly string[]).includes(saved)) {
      if (saved === 'nextMove' && hasSavedMultiplayerSession()) {
        return 'multiplayer';
      }
      return saved as LabTab;
    }
  } catch {
    // Ignore storage access errors
  }
  return 'play';
}

function AppShell() {
  const { locale, setLocale, isDark, toggleTheme, t } = usePreferences();
  const [inMultiplayerRoom, setInMultiplayerRoom] = useState<boolean>(() =>
    hasSavedMultiplayerSession(),
  );
  const [activeTab, setActiveTab] = useState<LabTab>(() => loadInitialActiveTab());
  const [keepMultiplayerMounted, setKeepMultiplayerMounted] = useState<boolean>(
    () => loadInitialActiveTab() === 'multiplayer' || hasSavedMultiplayerSession(),
  );
  const [menuOpen, setMenuOpen] = useState<boolean>(false);
  const [newTableSignal, setNewTableSignal] = useState<number>(0);
  const [randomNextMoveSignal, setRandomNextMoveSignal] = useState<number>(0);
  const [runDecisionSignal, setRunDecisionSignal] = useState<number>(0);
  const [runMcSignal, setRunMcSignal] = useState<number>(0);
  const [runSpotSignal, setRunSpotSignal] = useState<number>(0);
  const [runAiBenchSignal, setRunAiBenchSignal] = useState<number>(0);
  const [refreshModelLabSignal, setRefreshModelLabSignal] = useState<number>(0);
  const [spotPreset, setSpotPreset] = useState<SpotPreset | null>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMenuOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [menuOpen]);

  useEffect(() => {
    if (activeTab === 'multiplayer') {
      setKeepMultiplayerMounted(true);
    }
    try {
      window.sessionStorage.setItem(ACTIVE_TAB_STORAGE_KEY, activeTab);
    } catch {
      // Ignore storage access errors
    }
  }, [activeTab]);

  // Sync multiplayer lock state across browser tabs and eject from Next-Move Advisor if active
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === MP_SESSION_STORAGE_KEY || e.key === null) {
        setInMultiplayerRoom(hasSavedMultiplayerSession());
      }
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  useEffect(() => {
    if (inMultiplayerRoom && activeTab === 'nextMove') {
      setActiveTab('multiplayer');
    }
  }, [activeTab, inMultiplayerRoom]);

  const coreNavItems: Array<{ id: LabTab; label: string; desc: string; icon: typeof Spade }> = [
    {
      id: 'play',
      label: t.app.nav.play,
      desc: t.app.toolbar.sectionDescriptions.play,
      icon: Spade,
    },
    {
      id: 'multiplayer',
      label: t.app.nav.multiplayer,
      desc: t.app.toolbar.sectionDescriptions.multiplayer,
      icon: Users,
    },
    {
      id: 'rules',
      label: t.app.nav.rules,
      desc: t.app.toolbar.sectionDescriptions.rules,
      icon: BookOpen,
    },
  ];

  const researchNavItems: Array<{ id: LabTab; label: string; desc: string; icon: typeof Spade }> = [
    {
      id: 'nextMove',
      label: t.app.nav.nextMove,
      desc: t.app.toolbar.sectionDescriptions.nextMove,
      icon: Compass,
    },
    {
      id: 'decisionModel',
      label: t.app.nav.decisionModel,
      desc: t.app.toolbar.sectionDescriptions.decisionModel,
      icon: Calculator,
    },
    {
      id: 'strategy',
      label: t.app.nav.strategy,
      desc: t.app.toolbar.sectionDescriptions.strategy,
      icon: Grid3X3,
    },
    {
      id: 'spot',
      label: t.app.nav.spot,
      desc: t.app.toolbar.sectionDescriptions.spot,
      icon: SlidersHorizontal,
    },
    {
      id: 'montecarlo',
      label: t.app.nav.montecarlo,
      desc: t.app.toolbar.sectionDescriptions.montecarlo,
      icon: BarChart3,
    },
    {
      id: 'aiBenchmark',
      label: t.app.nav.aiBenchmark,
      desc: t.app.toolbar.sectionDescriptions.aiBenchmark,
      icon: Bot,
    },
    {
      id: 'modelLab',
      label: t.app.nav.modelLab,
      desc: t.app.toolbar.sectionDescriptions.modelLab,
      icon: FlaskConical,
    },
  ];

  const mobilePrimaryTabs: Array<{ id: LabTab; label: string; icon: typeof Spade }> = [
    { id: 'play', label: t.app.mobileNav.play, icon: Spade },
    { id: 'multiplayer', label: t.app.mobileNav.multiplayer, icon: Users },
    { id: 'rules', label: t.app.mobileNav.rules, icon: BookOpen },
    { id: 'nextMove', label: t.app.mobileNav.nextMove, icon: Compass },
  ];

  const activeNavLabel =
    [...coreNavItems, ...researchNavItems].find((item) => item.id === activeTab)?.label ??
    t.app.nav.play;

  const handleSelectTab = (tab: LabTab) => {
    if (tab === 'nextMove' && inMultiplayerRoom) {
      return;
    }
    setActiveTab(tab);
    setMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handlePrimaryCta = () => {
    if (activeTab === 'play') {
      setNewTableSignal((n) => n + 1);
    } else if (activeTab === 'nextMove' && !inMultiplayerRoom) {
      setRandomNextMoveSignal((n) => n + 1);
    } else if (activeTab === 'decisionModel') {
      setRunDecisionSignal((n) => n + 1);
    } else if (activeTab === 'montecarlo') {
      setRunMcSignal((n) => n + 1);
    } else if (activeTab === 'spot') {
      setRunSpotSignal((n) => n + 1);
    } else if (activeTab === 'aiBenchmark') {
      setRunAiBenchSignal((n) => n + 1);
    } else if (activeTab === 'modelLab') {
      setRefreshModelLabSignal((n) => n + 1);
    } else if (activeTab === 'multiplayer') {
      setActiveTab('play');
    } else {
      setActiveTab('play');
      setNewTableSignal((n) => n + 1);
    }
  };

  const handleInspectSpot = (card1: Rank, card2: Rank, upcard: Rank) => {
    setSpotPreset({ card1, card2, upcard, nonce: Date.now() });
    setActiveTab('spot');
    setMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const ctaLabel =
    activeTab === 'play'
      ? t.app.cta.play
      : activeTab === 'multiplayer'
        ? t.app.cta.multiplayer
        : activeTab === 'rules'
          ? t.app.cta.rules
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
                    : activeTab === 'modelLab'
                      ? t.app.cta.modelLab
                      : t.app.cta.strategy;

  const isDrawerSecondaryActive = DRAWER_SECONDARY_TABS.includes(activeTab);

  return (
    <div className="min-h-screen bg-[#F3EFE6] text-[#1A1714] transition-colors dark:bg-[#09130F] dark:text-[#F3EFE6]">
      <header className="sticky top-0 z-30 border-b border-[#DDD5C4] bg-[#FBF9F4]/95 backdrop-blur-md transition-colors dark:border-[#1E352B] dark:bg-[#0D1A15]/95">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:h-16 lg:px-8">
          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => setMenuOpen(true)}
              aria-expanded={menuOpen}
              aria-controls="blackjack-nav-drawer"
              aria-label={t.app.menuOpenAria}
              className="inline-flex min-h-[40px] items-center gap-2 rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-3 py-2 text-xs font-semibold text-[#1A1714] transition-colors hover:bg-[#E8E1D3] dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#F3EFE6] dark:hover:bg-[#162B22] sm:text-sm whitespace-nowrap shrink-0"
            >
              <Menu className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span className="hidden sm:inline">{t.app.menuBtn}</span>
            </button>

            <div className="flex items-center gap-2.5 shrink-0">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#D4AF37]/45 bg-[#0B3D2E] text-[#D4AF37] shadow-xs dark:bg-[#06241B]">
                <Spade className="h-4 w-4" aria-hidden="true" />
              </div>
              <span className="font-display text-base font-bold tracking-tight text-[#1A1714] dark:text-[#FBF9F4] sm:text-lg whitespace-nowrap">
                {t.app.brandName}
              </span>
            </div>
          </div>

          <div className="hidden min-w-0 md:flex items-center gap-2 text-sm font-medium text-[#574F45] dark:text-[#B8C6BF]">
            <span className="truncate">{activeNavLabel}</span>
          </div>

          <button
            type="button"
            onClick={handlePrimaryCta}
            className="min-h-[40px] rounded-lg border border-[#D4AF37]/30 bg-[#0B3D2E] px-3.5 py-2 text-xs font-semibold text-[#FBF9F4] transition-colors hover:bg-[#082E22] active:scale-[0.98] dark:border-[#D4AF37]/45 dark:bg-[#135A44] dark:hover:bg-[#186E53] sm:px-4 sm:text-sm whitespace-nowrap shrink-0"
          >
            {ctaLabel}
          </button>
        </div>
      </header>

      <main className={`mx-auto max-w-7xl px-3 sm:px-6 lg:px-8 ${activeTab === 'multiplayer' && inMultiplayerRoom ? 'py-2.5 sm:py-6' : 'py-4 sm:py-6'}`}>
        <div
          className={`mb-5 flex-wrap items-center justify-between gap-3 border-b border-[#DDD5C4] pb-3.5 dark:border-[#1E352B] sm:mb-6 sm:pb-4 ${
            activeTab === 'multiplayer' && inMultiplayerRoom ? 'hidden sm:flex' : 'flex'
          }`}
        >
          <p className="text-xs font-medium leading-relaxed text-[#5F564B] dark:text-[#9CB0A6]">
            {t.app.toolbar.sectionDescriptions[activeTab]}
          </p>

          <div className="flex items-center gap-2 shrink-0">
            <div
              role="group"
              aria-label={t.app.toolbar.languageLabel}
              className="flex items-center gap-1 rounded-lg border border-[#DDD5C4]/80 bg-[#E8E1D3] p-1 dark:border-[#1E352B] dark:bg-[#101F19]"
            >
              <button
                type="button"
                onClick={() => setLocale('zh-TW')}
                className={`min-h-[34px] rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  locale === 'zh-TW'
                    ? 'bg-[#FBF9F4] text-[#0B3D2E] shadow-xs dark:bg-[#193328] dark:text-[#EAD07A]'
                    : 'text-[#5F564B] hover:text-[#1A1714] dark:text-[#8FA59A] dark:hover:text-[#F3EFE6]'
                }`}
              >
                繁中
              </button>
              <button
                type="button"
                onClick={() => setLocale('en')}
                className={`min-h-[34px] rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  locale === 'en'
                    ? 'bg-[#FBF9F4] text-[#0B3D2E] shadow-xs dark:bg-[#193328] dark:text-[#EAD07A]'
                    : 'text-[#5F564B] hover:text-[#1A1714] dark:text-[#8FA59A] dark:hover:text-[#F3EFE6]'
                }`}
              >
                EN
              </button>
            </div>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? t.app.toolbar.switchToLight : t.app.toolbar.switchToDark}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-[#DDD5C4] bg-[#FBF9F4] px-3 py-1.5 text-xs font-medium text-[#3A332B] transition-colors hover:bg-[#E8E1D3] dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#E5DDD0] dark:hover:bg-[#162B22] whitespace-nowrap shrink-0"
            >
              {isDark ? (
                <Sun className="h-3.5 w-3.5 text-[#D4AF37]" aria-hidden="true" />
              ) : (
                <Moon className="h-3.5 w-3.5 text-[#331B12]" aria-hidden="true" />
              )}
              <span>{isDark ? t.app.toolbar.switchToLight : t.app.toolbar.switchToDark}</span>
            </button>
          </div>
        </div>

        {activeTab === 'play' && (
          <GameTableView newTableSignal={newTableSignal} onInspectSpot={handleInspectSpot} />
        )}
        {keepMultiplayerMounted && (
          <div className={activeTab === 'multiplayer' ? 'block' : 'hidden'}>
            <MultiplayerRoomView
              isActive={activeTab === 'multiplayer'}
              onSessionChange={setInMultiplayerRoom}
            />
          </div>
        )}
        {activeTab === 'rules' && <RulesGuideView onNavigate={handleSelectTab} />}
        {activeTab === 'nextMove' &&
          (inMultiplayerRoom ? (
            <div className="rounded-2xl border border-[#DDD5C4] bg-[#FBF9F4] p-8 text-center shadow-sm dark:border-[#1E352B] dark:bg-[#101F19]">
              <Lock
                className="mx-auto mb-3 h-6 w-6 text-[#967518] dark:text-[#EAD07A]"
                aria-hidden="true"
              />
              <p className="text-sm font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
                {t.multiplayer.nextMoveLockedHint}
              </p>
              <button
                type="button"
                onClick={() => handleSelectTab('multiplayer')}
                className="mt-4 min-h-[40px] rounded-lg bg-[#0B3D2E] px-4 py-2 text-xs font-semibold text-[#FBF9F4] transition-colors hover:bg-[#082E22] dark:bg-[#135A44] dark:hover:bg-[#186E53]"
              >
                {t.multiplayer.returnToTableBtn}
              </button>
            </div>
          ) : (
            <NextMoveAdvisorView randomSignal={randomNextMoveSignal} />
          ))}
        {activeTab === 'decisionModel' && <DecisionModelView runSignal={runDecisionSignal} />}
        {activeTab === 'montecarlo' && <MonteCarloView runSignal={runMcSignal} />}
        {activeTab === 'spot' && <SpotAnalyzerView runSignal={runSpotSignal} preset={spotPreset} />}
        {activeTab === 'strategy' && <StrategyMatrixView />}
        {activeTab === 'aiBenchmark' && <AIComparisonView runSignal={runAiBenchSignal} />}
        {activeTab === 'modelLab' && <ModelLabView refreshSignal={refreshModelLabSignal} />}
      </main>

      <footer className="mt-10 border-t border-[#DDD5C4] bg-[#FBF9F4] pt-5 pb-24 transition-colors dark:border-[#1E352B] dark:bg-[#0D1A15] lg:mt-12 lg:pb-5">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 text-xs text-[#695F53] dark:text-[#8FA59A] sm:px-6 lg:px-8">
          <span>{t.app.footerLeft}</span>
          <span className="hidden font-mono sm:inline">{t.app.footerRight}</span>
        </div>
      </footer>

      {/* Hamburger Slide-Over Navigation Drawer */}
      {menuOpen && (
        <div
          className="fixed inset-0 z-50 flex bg-[#06140F]/60 backdrop-blur-xs"
          onClick={() => setMenuOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label={t.app.menuTitle}
        >
          <aside
            id="blackjack-nav-drawer"
            className="flex h-full w-full max-w-sm flex-col border-r border-[#DDD5C4] bg-[#FBF9F4] shadow-2xl dark:border-[#1E352B] dark:bg-[#0D1A15]"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex h-16 items-center justify-between border-b border-[#DDD5C4] px-5 dark:border-[#1E352B]">
              <div className="flex items-center gap-2.5">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#D4AF37]/45 bg-[#0B3D2E] text-[#D4AF37] dark:bg-[#06241B]">
                  <Spade className="h-4 w-4" aria-hidden="true" />
                </div>
                <span className="font-display text-base font-bold text-[#1A1714] dark:text-[#FBF9F4]">
                  {t.app.menuTitle}
                </span>
              </div>

              <button
                type="button"
                onClick={() => setMenuOpen(false)}
                aria-label={t.app.menuCloseAria}
                className="flex min-h-[40px] min-w-[40px] items-center justify-center rounded-lg text-[#5F564B] transition-colors hover:bg-[#E8E1D3] hover:text-[#1A1714] dark:text-[#8FA59A] dark:hover:bg-[#162B22] dark:hover:text-[#FBF9F4]"
              >
                <X className="h-5 w-5" aria-hidden="true" />
              </button>
            </div>

            <nav aria-label={t.app.navAria} className="flex-1 overflow-y-auto px-4 py-5">
              <div className="mb-6">
                <p className="mb-2.5 px-2 text-xs font-semibold text-[#695F53] dark:text-[#8FA59A]">
                  {t.app.menuGroups.core}
                </p>
                <div className="flex flex-col gap-2">
                  {coreNavItems.map((item) => {
                    const Icon = item.icon;
                    const active = activeTab === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => handleSelectTab(item.id)}
                        className={`flex min-h-[54px] w-full items-center gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-colors ${
                          active
                            ? 'border-[#D4AF37]/75 bg-[#0B3D2E]/8 text-[#0B3D2E] dark:border-[#D4AF37]/60 dark:bg-[#135A44]/28 dark:text-[#FBF9F4]'
                            : 'border-[#DDD5C4] bg-[#F3EFE6]/75 text-[#2E2924] hover:bg-[#E8E1D3] dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#E5DDD0] dark:hover:bg-[#162B22]'
                        }`}
                      >
                        <div
                          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
                            active
                              ? 'bg-[#0B3D2E] text-[#D4AF37] dark:bg-[#135A44] dark:text-[#EAD07A]'
                              : 'bg-[#FBF9F4] text-[#5F564B] dark:bg-[#09130F] dark:text-[#9CB0A6]'
                          }`}
                        >
                          <Icon className="h-4 w-4" aria-hidden="true" />
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="text-sm font-semibold">{item.label}</div>
                          <div className="truncate text-xs text-[#695F53] dark:text-[#8FA59A]">
                            {item.desc}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <p className="mb-2.5 px-2 text-xs font-semibold text-[#695F53] dark:text-[#8FA59A]">
                  {t.app.menuGroups.research}
                </p>
                <div className="flex flex-col gap-2">
                  {researchNavItems.map((item) => {
                    const isLocked = item.id === 'nextMove' && inMultiplayerRoom;
                    const Icon = isLocked ? Lock : item.icon;
                    const active = activeTab === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        disabled={isLocked}
                        aria-disabled={isLocked || undefined}
                        onClick={() => handleSelectTab(item.id)}
                        className={`flex min-h-[54px] w-full items-center gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-colors ${
                          isLocked
                            ? 'cursor-not-allowed border-[#DDD5C4]/60 bg-[#F3EFE6]/45 text-[#8A8073] opacity-65 dark:border-[#1E352B]/60 dark:bg-[#0B1612]/55 dark:text-[#667B71]'
                            : active
                              ? 'border-[#D4AF37]/75 bg-[#0B3D2E]/8 text-[#0B3D2E] dark:border-[#D4AF37]/60 dark:bg-[#135A44]/28 dark:text-[#FBF9F4]'
                              : 'border-[#DDD5C4] bg-[#F3EFE6]/75 text-[#2E2924] hover:bg-[#E8E1D3] dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#E5DDD0] dark:hover:bg-[#162B22]'
                        }`}
                      >
                        <div
                          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
                            isLocked
                              ? 'bg-[#E8E1D3] text-[#8A8073] dark:bg-[#142720] dark:text-[#667B71]'
                              : active
                                ? 'bg-[#0B3D2E] text-[#D4AF37] dark:bg-[#135A44] dark:text-[#EAD07A]'
                                : 'bg-[#FBF9F4] text-[#5F564B] dark:bg-[#09130F] dark:text-[#9CB0A6]'
                          }`}
                        >
                          <Icon className="h-4 w-4" aria-hidden="true" />
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="text-sm font-semibold">{item.label}</div>
                          <div className="truncate text-xs text-[#695F53] dark:text-[#8FA59A]">
                            {isLocked ? t.multiplayer.nextMoveLockedHint : item.desc}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </nav>
          </aside>
        </div>
      )}

      {/* Mobile Fixed Bottom Tab Bar */}
      <nav
        aria-label={t.app.navAria}
        className="fixed inset-x-0 bottom-0 z-40 border-t border-[#DDD5C4] bg-[#FBF9F4]/95 pb-[env(safe-area-inset-bottom)] backdrop-blur-md dark:border-[#1E352B] dark:bg-[#0D1A15]/95 lg:hidden"
      >
        <div className="grid h-16 grid-cols-5 items-center">
          {mobilePrimaryTabs.map((item) => {
            const isLocked = item.id === 'nextMove' && inMultiplayerRoom;
            const Icon = isLocked ? Lock : item.icon;
            const active = activeTab === item.id && !menuOpen;
            return (
              <button
                key={item.id}
                type="button"
                disabled={isLocked}
                aria-disabled={isLocked || undefined}
                title={isLocked ? t.multiplayer.nextMoveLockedHint : undefined}
                onClick={() => handleSelectTab(item.id)}
                className={`flex h-full flex-col items-center justify-center gap-1 px-1 transition-colors ${
                  isLocked
                    ? 'cursor-not-allowed text-[#9B9184] opacity-55 dark:text-[#556B61]'
                    : active
                      ? 'text-[#0B3D2E] dark:text-[#EAD07A]'
                      : 'text-[#695F53] hover:text-[#1A1714] dark:text-[#8FA59A] dark:hover:text-[#FBF9F4]'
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
            onClick={() => setMenuOpen((v) => !v)}
            aria-expanded={menuOpen}
            className={`flex h-full flex-col items-center justify-center gap-1 px-1 transition-colors ${
              isDrawerSecondaryActive || menuOpen
                ? 'text-[#0B3D2E] dark:text-[#EAD07A]'
                : 'text-[#695F53] hover:text-[#1A1714] dark:text-[#8FA59A] dark:hover:text-[#FBF9F4]'
            }`}
          >
            <Menu className="h-5 w-5 shrink-0" aria-hidden="true" />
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
