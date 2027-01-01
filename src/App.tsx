import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { MotionConfig } from 'motion/react';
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
import type { SpotPreset } from './components/SpotAnalyzerView';
import { PreferencesProvider, usePreferences } from './contexts/PreferencesContext';
import type { Rank } from './types/blackjack';
import { hasSavedMultiplayerSession, MP_SESSION_STORAGE_KEY } from './utils/multiplayerSession';
import {
  buildLabUrl,
  isValidLabTab,
  type LabTab,
  type ModelLabSubTab,
  parseLabRoute,
} from './utils/routing';

const AIComparisonView = lazy(() =>
  import('./components/AIComparisonView').then((m) => ({ default: m.AIComparisonView })),
);
const DecisionModelView = lazy(() =>
  import('./components/DecisionModelView').then((m) => ({ default: m.DecisionModelView })),
);
const GameTableView = lazy(() =>
  import('./components/GameTableView').then((m) => ({ default: m.GameTableView })),
);
const MonteCarloView = lazy(() =>
  import('./components/MonteCarloView').then((m) => ({ default: m.MonteCarloView })),
);
const ModelLabView = lazy(() =>
  import('./components/modelLab/ModelLabView').then((m) => ({ default: m.ModelLabView })),
);
const MultiplayerRoomView = lazy(() =>
  import('./components/MultiplayerRoomView').then((m) => ({ default: m.MultiplayerRoomView })),
);
const NextMoveAdvisorView = lazy(() =>
  import('./components/NextMoveAdvisorView').then((m) => ({ default: m.NextMoveAdvisorView })),
);
const RulesGuideView = lazy(() =>
  import('./components/RulesGuideView').then((m) => ({ default: m.RulesGuideView })),
);
const SpotAnalyzerView = lazy(() =>
  import('./components/SpotAnalyzerView').then((m) => ({ default: m.SpotAnalyzerView })),
);
const StrategyMatrixView = lazy(() =>
  import('./components/StrategyMatrixView').then((m) => ({ default: m.StrategyMatrixView })),
);

const DRAWER_SECONDARY_TABS: readonly LabTab[] = [
  'decisionModel',
  'montecarlo',
  'spot',
  'aiBenchmark',
  'modelLab',
];

const DESKTOP_QUICK_TABS: readonly LabTab[] = ['play', 'multiplayer', 'nextMove', 'modelLab'];

const ACTIVE_TAB_STORAGE_KEY = 'blackjack_lab_active_tab_v1';

function loadInitialRoute(): {
  tab: LabTab;
  modelId: string | null;
  subTab: ModelLabSubTab | null;
} {
  try {
    const parsed = parseLabRoute(window.location.search, window.location.hash);
    if (parsed.tab) {
      if (parsed.tab === 'nextMove' && hasSavedMultiplayerSession()) {
        return { tab: 'multiplayer', modelId: null, subTab: null };
      }
      return { tab: parsed.tab, modelId: parsed.modelId, subTab: parsed.subTab };
    }
    const saved = window.sessionStorage.getItem(ACTIVE_TAB_STORAGE_KEY);
    if (isValidLabTab(saved)) {
      if (saved === 'nextMove' && hasSavedMultiplayerSession()) {
        return { tab: 'multiplayer', modelId: null, subTab: null };
      }
      return { tab: saved, modelId: null, subTab: null };
    }
  } catch {
    // Ignore storage/location access errors
  }
  return { tab: 'play', modelId: null, subTab: null };
}

function ViewLoadingFallback() {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex min-h-[320px] flex-col items-center justify-center rounded-2xl border border-mc-border bg-mc-ivory p-8 text-center dark:border-mc-border-dark dark:bg-mc-surface-dark"
    >
      <div className="h-7 w-7 animate-spin rounded-full border-2 border-mc-border border-t-mc-pine dark:border-mc-border-dark dark:border-t-mc-gold" />
      <p className="mt-3 text-xs font-medium text-[#5F564B] dark:text-[#9CB0A6]">Loading…</p>
    </div>
  );
}

function AppShell() {
  const { locale, setLocale, isDark, toggleTheme, t } = usePreferences();
  const initialRouteRef = useRef(loadInitialRoute());
  const [inMultiplayerRoom, setInMultiplayerRoom] = useState<boolean>(() =>
    hasSavedMultiplayerSession(),
  );
  const [activeTab, setActiveTab] = useState<LabTab>(() => initialRouteRef.current.tab);
  const [modelLabRoute, setModelLabRoute] = useState<{
    modelId: string | null;
    subTab: ModelLabSubTab;
  }>(() => ({
    modelId: initialRouteRef.current.modelId,
    subTab: initialRouteRef.current.subTab ?? 'explorer',
  }));
  const [menuOpen, setMenuOpen] = useState<boolean>(false);
  const [newTableSignal, setNewTableSignal] = useState<number>(0);
  const [randomNextMoveSignal, setRandomNextMoveSignal] = useState<number>(0);
  const [runDecisionSignal, setRunDecisionSignal] = useState<number>(0);
  const [runMcSignal, setRunMcSignal] = useState<number>(0);
  const [runSpotSignal, setRunSpotSignal] = useState<number>(0);
  const [runAiBenchSignal, setRunAiBenchSignal] = useState<number>(0);
  const [refreshModelLabSignal, setRefreshModelLabSignal] = useState<number>(0);
  const [spotPreset, setSpotPreset] = useState<SpotPreset | null>(null);

  const drawerRef = useRef<HTMLElement | null>(null);
  const drawerCloseRef = useRef<HTMLButtonElement | null>(null);
  const lastFocusedRef = useRef<HTMLElement | null>(null);

  // Sync URL history whenever tab changes (avoid polluting history on initial mount)
  const isFirstUrlSyncRef = useRef(true);
  useEffect(() => {
    try {
      window.sessionStorage.setItem(ACTIVE_TAB_STORAGE_KEY, activeTab);
      const nextUrl = buildLabUrl(window.location.pathname, window.location.search, {
        tab: activeTab,
        modelId: activeTab === 'modelLab' ? modelLabRoute.modelId : null,
        subTab: activeTab === 'modelLab' ? modelLabRoute.subTab : null,
      });
      const currentUrl = `${window.location.pathname}${window.location.search}`;
      if (isFirstUrlSyncRef.current) {
        isFirstUrlSyncRef.current = false;
        if (nextUrl !== currentUrl) {
          window.history.replaceState({ tab: activeTab }, '', nextUrl);
        }
      } else if (nextUrl !== currentUrl) {
        window.history.pushState({ tab: activeTab }, '', nextUrl);
      }
    } catch {
      // Ignore storage/history access errors in restricted iframes
    }
  }, [activeTab, modelLabRoute.modelId, modelLabRoute.subTab]);

  // Browser back/forward button support
  useEffect(() => {
    const onPopState = () => {
      const parsed = parseLabRoute(window.location.search, window.location.hash);
      const nextTab = parsed.tab ?? 'play';
      if (nextTab === 'nextMove' && hasSavedMultiplayerSession()) {
        setActiveTab('multiplayer');
        return;
      }
      setActiveTab(nextTab);
      if (nextTab === 'modelLab') {
        setModelLabRoute({
          modelId: parsed.modelId,
          subTab: parsed.subTab ?? 'explorer',
        });
      }
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  // Accessible drawer focus trap + Escape close + focus restoration
  useEffect(() => {
    if (!menuOpen) return;
    lastFocusedRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const focusTimer = window.setTimeout(() => drawerCloseRef.current?.focus(), 0);

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setMenuOpen(false);
        return;
      }
      if (e.key === 'Tab' && drawerRef.current) {
        const focusable = Array.from(
          drawerRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
          ),
        );
        if (focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.clearTimeout(focusTimer);
      window.removeEventListener('keydown', onKeyDown);
      lastFocusedRef.current?.focus();
    };
  }, [menuOpen]);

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
    { id: 'play', label: t.app.nav.play, desc: t.app.toolbar.sectionDescriptions.play, icon: Spade },
    { id: 'multiplayer', label: t.app.nav.multiplayer, desc: t.app.toolbar.sectionDescriptions.multiplayer, icon: Users },
    { id: 'rules', label: t.app.nav.rules, desc: t.app.toolbar.sectionDescriptions.rules, icon: BookOpen },
  ];

  const researchNavItems: Array<{ id: LabTab; label: string; desc: string; icon: typeof Spade }> = [
    { id: 'nextMove', label: t.app.nav.nextMove, desc: t.app.toolbar.sectionDescriptions.nextMove, icon: Compass },
    { id: 'decisionModel', label: t.app.nav.decisionModel, desc: t.app.toolbar.sectionDescriptions.decisionModel, icon: Calculator },
    { id: 'strategy', label: t.app.nav.strategy, desc: t.app.toolbar.sectionDescriptions.strategy, icon: Grid3X3 },
    { id: 'spot', label: t.app.nav.spot, desc: t.app.toolbar.sectionDescriptions.spot, icon: SlidersHorizontal },
    { id: 'montecarlo', label: t.app.nav.montecarlo, desc: t.app.toolbar.sectionDescriptions.montecarlo, icon: BarChart3 },
    { id: 'aiBenchmark', label: t.app.nav.aiBenchmark, desc: t.app.toolbar.sectionDescriptions.aiBenchmark, icon: Bot },
    { id: 'modelLab', label: t.app.nav.modelLab, desc: t.app.toolbar.sectionDescriptions.modelLab, icon: FlaskConical },
  ];

  const allNavItems = [...coreNavItems, ...researchNavItems];
  const desktopQuickItems = DESKTOP_QUICK_TABS.map((id) =>
    allNavItems.find((item) => item.id === id)!,
  );

  const mobilePrimaryTabs: Array<{ id: LabTab; label: string; icon: typeof Spade }> = [
    { id: 'play', label: t.app.mobileNav.play, icon: Spade },
    { id: 'multiplayer', label: t.app.mobileNav.multiplayer, icon: Users },
    { id: 'rules', label: t.app.mobileNav.rules, icon: BookOpen },
    { id: 'nextMove', label: t.app.mobileNav.nextMove, icon: Compass },
  ];

  const activeNavLabel =
    allNavItems.find((item) => item.id === activeTab)?.label ?? t.app.nav.play;

  const handleSelectTab = (tab: LabTab) => {
    if (tab === 'nextMove' && inMultiplayerRoom) {
      return;
    }
    setActiveTab(tab);
    setMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'auto' });
  };

  const handleModelLabRouteChange = useCallback(
    (next: { modelId: string | null; subTab: ModelLabSubTab }) => {
      setModelLabRoute((prev) =>
        prev.modelId === next.modelId && prev.subTab === next.subTab ? prev : next,
      );
    },
    [],
  );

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
    window.scrollTo({ top: 0, behavior: 'auto' });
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

  // Only keep MultiplayerRoomView mounted hidden when the user actually holds an active session
  const shouldMountMultiplayer = activeTab === 'multiplayer' || inMultiplayerRoom;

  return (
    <div className="min-h-screen bg-mc-canvas text-mc-ink transition-colors dark:bg-mc-obsidian dark:text-mc-canvas">
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {activeNavLabel}
      </div>

      <header className="sticky top-0 z-30 border-b border-mc-border bg-mc-ivory/95 backdrop-blur-md transition-colors dark:border-mc-border-dark dark:bg-[#0D1A15]/95">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-3 px-4 sm:px-6 lg:h-16 lg:px-8">
          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => setMenuOpen(true)}
              aria-expanded={menuOpen}
              aria-controls="blackjack-nav-drawer"
              aria-label={t.app.menuOpenAria}
              className="inline-flex min-h-[40px] items-center gap-2 rounded-lg border border-mc-border bg-mc-canvas px-3 py-2 text-xs font-semibold text-mc-ink transition-colors hover:bg-mc-linen dark:border-mc-border-dark dark:bg-mc-surface-dark dark:text-mc-canvas dark:hover:bg-[#162B22] sm:text-sm whitespace-nowrap shrink-0"
            >
              <Menu className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span className="hidden sm:inline">{t.app.menuBtn}</span>
            </button>

            <button
              type="button"
              onClick={() => handleSelectTab('play')}
              className="flex min-h-[40px] items-center gap-2.5 rounded-lg pr-1 shrink-0"
            >
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-mc-gold/45 bg-mc-pine text-mc-gold shadow-xs dark:bg-mc-pine-deep">
                <Spade className="h-4 w-4" aria-hidden="true" />
              </div>
              <span className="font-display text-base font-bold tracking-tight text-mc-ink dark:text-mc-ivory sm:text-lg whitespace-nowrap">
                {t.app.brandName}
              </span>
            </button>
          </div>

          {/* Direct desktop navigation for core & research destinations */}
          <nav
            aria-label={t.app.navAria}
            className="hidden items-center gap-1 lg:flex"
          >
            {desktopQuickItems.map((item) => {
              const isLocked = item.id === 'nextMove' && inMultiplayerRoom;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  disabled={isLocked}
                  aria-disabled={isLocked || undefined}
                  aria-current={active ? 'page' : undefined}
                  title={isLocked ? t.multiplayer.nextMoveLockedHint : undefined}
                  onClick={() => handleSelectTab(item.id)}
                  className={`inline-flex min-h-[40px] items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors whitespace-nowrap shrink-0 ${
                    isLocked
                      ? 'cursor-not-allowed text-[#8A8073] opacity-55 dark:text-[#667B71]'
                      : active
                        ? 'bg-mc-pine/10 text-mc-pine dark:bg-mc-pine-light/30 dark:text-mc-gold-bright'
                        : 'text-[#4F473E] hover:bg-mc-linen hover:text-mc-ink dark:text-[#A9BDB3] dark:hover:bg-[#162B22] dark:hover:text-mc-ivory'
                  }`}
                >
                  {isLocked && <Lock className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            <span className="hidden truncate text-xs font-medium text-[#574F45] dark:text-[#B8C6BF] md:inline lg:hidden">
              {activeNavLabel}
            </span>
            <button
              type="button"
              onClick={handlePrimaryCta}
              className="min-h-[40px] rounded-lg border border-mc-gold/30 bg-mc-pine px-3.5 py-2 text-xs font-semibold text-mc-ivory transition-colors hover:bg-[#082E22] active:scale-[0.98] dark:border-mc-gold/45 dark:bg-mc-pine-light dark:hover:bg-[#186E53] sm:px-4 sm:text-sm whitespace-nowrap shrink-0"
            >
              {ctaLabel}
            </button>
          </div>
        </div>
      </header>

      <main
        className={`mx-auto max-w-7xl px-3 sm:px-6 lg:px-8 ${
          activeTab === 'multiplayer' && inMultiplayerRoom ? 'py-2.5 sm:py-5' : 'py-3.5 sm:py-5'
        }`}
      >
        {/* Toolbar row: desktop/tablet visible; hidden on short mobile viewports to preserve table height */}
        <div
          className={`mb-5 hidden flex-wrap items-center justify-between gap-3 border-b border-mc-border pb-3.5 dark:border-mc-border-dark sm:flex sm:mb-6 sm:pb-4`}
        >
          <p className="text-xs font-medium leading-relaxed text-[#5F564B] dark:text-[#9CB0A6]">
            {t.app.toolbar.sectionDescriptions[activeTab]}
          </p>

          <div className="flex items-center gap-2 shrink-0">
            <div
              role="group"
              aria-label={t.app.toolbar.languageLabel}
              className="flex items-center gap-1 rounded-lg border border-mc-border/80 bg-mc-linen p-0.5 dark:border-mc-border-dark dark:bg-mc-surface-dark"
            >
              <button
                type="button"
                aria-pressed={locale === 'zh-TW'}
                onClick={() => setLocale('zh-TW')}
                className={`min-h-[40px] rounded-md px-3 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  locale === 'zh-TW'
                    ? 'bg-mc-ivory text-mc-pine shadow-xs dark:bg-[#193328] dark:text-mc-gold-bright'
                    : 'text-[#5F564B] hover:text-mc-ink dark:text-[#8FA59A] dark:hover:text-mc-canvas'
                }`}
              >
                繁中
              </button>
              <button
                type="button"
                aria-pressed={locale === 'en'}
                onClick={() => setLocale('en')}
                className={`min-h-[40px] rounded-md px-3 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  locale === 'en'
                    ? 'bg-mc-ivory text-mc-pine shadow-xs dark:bg-[#193328] dark:text-mc-gold-bright'
                    : 'text-[#5F564B] hover:text-mc-ink dark:text-[#8FA59A] dark:hover:text-mc-canvas'
                }`}
              >
                EN
              </button>
            </div>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? t.app.toolbar.switchToLight : t.app.toolbar.switchToDark}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-mc-border bg-mc-ivory px-3 py-1.5 text-xs font-medium text-[#3A332B] transition-colors hover:bg-mc-linen dark:border-mc-border-dark dark:bg-mc-surface-dark dark:text-[#E5DDD0] dark:hover:bg-[#162B22] whitespace-nowrap shrink-0"
            >
              {isDark ? (
                <Sun className="h-3.5 w-3.5 text-mc-gold" aria-hidden="true" />
              ) : (
                <Moon className="h-3.5 w-3.5 text-mc-walnut" aria-hidden="true" />
              )}
              <span>{isDark ? t.app.toolbar.switchToLight : t.app.toolbar.switchToDark}</span>
            </button>
          </div>
        </div>

        <Suspense fallback={<ViewLoadingFallback />}>
          {activeTab === 'play' && (
            <GameTableView newTableSignal={newTableSignal} onInspectSpot={handleInspectSpot} />
          )}
          {shouldMountMultiplayer && (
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
              <div className="rounded-2xl border border-mc-border bg-mc-ivory p-8 text-center shadow-sm dark:border-mc-border-dark dark:bg-mc-surface-dark">
                <Lock
                  className="mx-auto mb-3 h-6 w-6 text-mc-gold-deep dark:text-mc-gold-bright"
                  aria-hidden="true"
                />
                <p className="text-sm font-semibold text-mc-ink dark:text-mc-ivory">
                  {t.multiplayer.nextMoveLockedHint}
                </p>
                <button
                  type="button"
                  onClick={() => handleSelectTab('multiplayer')}
                  className="mt-4 min-h-[40px] rounded-lg bg-mc-pine px-4 py-2 text-xs font-semibold text-mc-ivory transition-colors hover:bg-[#082E22] dark:bg-mc-pine-light dark:hover:bg-[#186E53]"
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
          {activeTab === 'modelLab' && (
            <ModelLabView
              refreshSignal={refreshModelLabSignal}
              initialSubTab={modelLabRoute.subTab}
              initialModelId={modelLabRoute.modelId}
              onRouteChange={handleModelLabRouteChange}
            />
          )}
        </Suspense>
      </main>

      <footer className="mt-10 border-t border-mc-border bg-mc-ivory pt-5 pb-24 transition-colors dark:border-mc-border-dark dark:bg-[#0D1A15] lg:mt-12 lg:pb-5">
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
            ref={drawerRef}
            id="blackjack-nav-drawer"
            className="flex h-full w-full max-w-sm flex-col border-r border-mc-border bg-mc-ivory shadow-2xl dark:border-mc-border-dark dark:bg-[#0D1A15]"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex h-16 items-center justify-between border-b border-mc-border px-5 dark:border-mc-border-dark">
              <div className="flex items-center gap-2.5">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-mc-gold/45 bg-mc-pine text-mc-gold dark:bg-mc-pine-deep">
                  <Spade className="h-4 w-4" aria-hidden="true" />
                </div>
                <span className="font-display text-base font-bold text-mc-ink dark:text-mc-ivory">
                  {t.app.menuTitle}
                </span>
              </div>

              <button
                ref={drawerCloseRef}
                type="button"
                onClick={() => setMenuOpen(false)}
                aria-label={t.app.menuCloseAria}
                className="flex min-h-[40px] min-w-[40px] items-center justify-center rounded-lg text-[#5F564B] transition-colors hover:bg-mc-linen hover:text-mc-ink dark:text-[#8FA59A] dark:hover:bg-[#162B22] dark:hover:text-mc-ivory"
              >
                <X className="h-5 w-5" aria-hidden="true" />
              </button>
            </div>

            <nav aria-label={t.app.navAria} className="flex-1 overflow-y-auto px-4 py-5">
              {/* Mobile-accessible language & theme controls */}
              <div className="mb-5 flex items-center justify-between gap-2 border-b border-mc-border pb-4 dark:border-mc-border-dark sm:hidden">
                <div
                  role="group"
                  aria-label={t.app.toolbar.languageLabel}
                  className="flex items-center gap-1 rounded-lg border border-mc-border/80 bg-mc-linen p-0.5 dark:border-mc-border-dark dark:bg-mc-surface-dark"
                >
                  <button
                    type="button"
                    aria-pressed={locale === 'zh-TW'}
                    onClick={() => setLocale('zh-TW')}
                    className={`min-h-[40px] rounded-md px-3 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                      locale === 'zh-TW'
                        ? 'bg-mc-ivory text-mc-pine shadow-xs dark:bg-[#193328] dark:text-mc-gold-bright'
                        : 'text-[#5F564B] dark:text-[#8FA59A]'
                    }`}
                  >
                    繁中
                  </button>
                  <button
                    type="button"
                    aria-pressed={locale === 'en'}
                    onClick={() => setLocale('en')}
                    className={`min-h-[40px] rounded-md px-3 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                      locale === 'en'
                        ? 'bg-mc-ivory text-mc-pine shadow-xs dark:bg-[#193328] dark:text-mc-gold-bright'
                        : 'text-[#5F564B] dark:text-[#8FA59A]'
                    }`}
                  >
                    EN
                  </button>
                </div>

                <button
                  type="button"
                  onClick={toggleTheme}
                  aria-label={isDark ? t.app.toolbar.switchToLight : t.app.toolbar.switchToDark}
                  className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-mc-border bg-mc-canvas px-3 py-1.5 text-xs font-medium text-[#3A332B] dark:border-mc-border-dark dark:bg-mc-surface-dark dark:text-[#E5DDD0] whitespace-nowrap"
                >
                  {isDark ? (
                    <Sun className="h-3.5 w-3.5 text-mc-gold" aria-hidden="true" />
                  ) : (
                    <Moon className="h-3.5 w-3.5 text-mc-walnut" aria-hidden="true" />
                  )}
                  <span>{isDark ? t.app.toolbar.switchToLight : t.app.toolbar.switchToDark}</span>
                </button>
              </div>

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
                        aria-current={active ? 'page' : undefined}
                        onClick={() => handleSelectTab(item.id)}
                        className={`flex min-h-[54px] w-full items-center gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-colors ${
                          active
                            ? 'border-mc-gold/75 bg-mc-pine/8 text-mc-pine dark:border-mc-gold/60 dark:bg-mc-pine-light/28 dark:text-mc-ivory'
                            : 'border-mc-border bg-mc-canvas/75 text-[#2E2924] hover:bg-mc-linen dark:border-mc-border-dark dark:bg-mc-surface-dark dark:text-[#E5DDD0] dark:hover:bg-[#162B22]'
                        }`}
                      >
                        <div
                          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
                            active
                              ? 'bg-mc-pine text-mc-gold dark:bg-mc-pine-light dark:text-mc-gold-bright'
                              : 'bg-mc-ivory text-[#5F564B] dark:bg-mc-obsidian dark:text-[#9CB0A6]'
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
                        aria-current={active ? 'page' : undefined}
                        onClick={() => handleSelectTab(item.id)}
                        className={`flex min-h-[54px] w-full items-center gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-colors ${
                          isLocked
                            ? 'cursor-not-allowed border-mc-border/60 bg-mc-canvas/45 text-[#8A8073] opacity-65 dark:border-mc-border-dark/60 dark:bg-[#0B1612]/55 dark:text-[#667B71]'
                            : active
                              ? 'border-mc-gold/75 bg-mc-pine/8 text-mc-pine dark:border-mc-gold/60 dark:bg-mc-pine-light/28 dark:text-mc-ivory'
                              : 'border-mc-border bg-mc-canvas/75 text-[#2E2924] hover:bg-mc-linen dark:border-mc-border-dark dark:bg-mc-surface-dark dark:text-[#E5DDD0] dark:hover:bg-[#162B22]'
                        }`}
                      >
                        <div
                          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
                            isLocked
                              ? 'bg-mc-linen text-[#8A8073] dark:bg-[#142720] dark:text-[#667B71]'
                              : active
                                ? 'bg-mc-pine text-mc-gold dark:bg-mc-pine-light dark:text-mc-gold-bright'
                                : 'bg-mc-ivory text-[#5F564B] dark:bg-mc-obsidian dark:text-[#9CB0A6]'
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
        className="fixed inset-x-0 bottom-0 z-40 border-t border-mc-border bg-mc-ivory/95 pb-[env(safe-area-inset-bottom)] backdrop-blur-md dark:border-mc-border-dark dark:bg-[#0D1A15]/95 lg:hidden"
      >
        <div className="grid h-14 grid-cols-5 items-center">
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
                aria-current={active ? 'page' : undefined}
                title={isLocked ? t.multiplayer.nextMoveLockedHint : undefined}
                onClick={() => handleSelectTab(item.id)}
                className={`flex h-full min-h-[44px] flex-col items-center justify-center gap-0.5 px-1 transition-colors ${
                  isLocked
                    ? 'cursor-not-allowed text-[#9B9184] opacity-55 dark:text-[#556B61]'
                    : active
                      ? 'text-mc-pine dark:text-mc-gold-bright'
                      : 'text-[#695F53] hover:text-mc-ink dark:text-[#8FA59A] dark:hover:text-mc-ivory'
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
            className={`flex h-full min-h-[44px] flex-col items-center justify-center gap-0.5 px-1 transition-colors ${
              isDrawerSecondaryActive || menuOpen
                ? 'text-mc-pine dark:text-mc-gold-bright'
                : 'text-[#695F53] hover:text-mc-ink dark:text-[#8FA59A] dark:hover:text-mc-ivory'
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
    <MotionConfig reducedMotion="user">
      <PreferencesProvider>
        <AppShell />
      </PreferencesProvider>
    </MotionConfig>
  );
}
