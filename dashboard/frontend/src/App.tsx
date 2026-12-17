import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { keepPreviousData, useQuery, useQueryClient } from '@tanstack/react-query';
import { api } from './api';
import { AlertsDrawer } from './components/AlertsDrawer';
import { ChannelView } from './components/ChannelView';
import { LineageView } from './components/LineageView';
import { LoginGate } from './components/LoginGate';
import { RunPickerDrawer } from './components/RunPickerDrawer';
import { SettingsDrawer } from './components/SettingsDrawer';
import { StrengthView } from './components/StrengthView';
import { TrainingView } from './components/TrainingView';
import { formatSyncClock } from './format';
import { clearEtagCache } from './sync/etagCache';
import { clearPersistedQueryCache } from './sync/queryClient';
import { useSyncBridge } from './sync/useSyncBridge';
import type {
  AlertEvent,
  AuthStatus,
  ChannelSubTab,
  ServerSettings,
  StrengthSubTab,
  TabId,
} from './types';

interface ParsedRoute {
  tab: TabId;
  strengthSubTab: StrengthSubTab;
  channelSubTab: ChannelSubTab;
  channelTopic: string;
}

function parseRouteFromLocation(): ParsedRoute {
  if (typeof window === 'undefined') {
    return { tab: 'training', strengthSubTab: 'gauntlet', channelSubTab: 'board', channelTopic: '' };
  }
  const parts = window.location.pathname
    .replace(/^\/+|\/+$/g, '')
    .toLowerCase()
    .split('/')
    .filter(Boolean);
  const sp = new URLSearchParams(window.location.search);
  const topicParam = (sp.get('topic') || '').trim();

  const first = parts[0] || '';
  const second = parts[1] || '';

  if (first === 'strength' || first === 'benchmarks' || first === 'league') {
    let sub: StrengthSubTab = 'gauntlet';
    if (first === 'league' || second === 'zoo' || second === 'league') sub = 'zoo';
    else if (second === 'mechanics' || second === 'diag') sub = 'mechanics';
    return { tab: 'strength', strengthSubTab: sub, channelSubTab: 'board', channelTopic: '' };
  }
  if (first === 'lineage') {
    return { tab: 'lineage', strengthSubTab: 'gauntlet', channelSubTab: 'board', channelTopic: '' };
  }
  if (first === 'channel' || first === 'board' || first === 'devices') {
    const sub: ChannelSubTab =
      first === 'devices' || second === 'devices' ? 'devices' : 'board';
    return { tab: 'channel', strengthSubTab: 'gauntlet', channelSubTab: sub, channelTopic: topicParam };
  }
  return { tab: 'training', strengthSubTab: 'gauntlet', channelSubTab: 'board', channelTopic: '' };
}

function buildRouteUrl(
  tab: TabId,
  strengthSubTab: StrengthSubTab,
  channelSubTab: ChannelSubTab,
  channelTopic: string
): string {
  if (tab === 'strength') {
    return `/strength/${strengthSubTab}`;
  }
  if (tab === 'lineage') {
    return '/lineage';
  }
  if (tab === 'channel') {
    const base = `/channel/${channelSubTab}`;
    if (channelSubTab === 'board' && channelTopic.trim()) {
      return `${base}?topic=${encodeURIComponent(channelTopic.trim())}`;
    }
    return base;
  }
  return '/training';
}

export const App: React.FC = () => {
  const queryClient = useQueryClient();
  const initialRoute = useRef<ParsedRoute | null>(null);
  if (initialRoute.current === null) {
    initialRoute.current = parseRouteFromLocation();
  }

  const [auth, setAuth] = useState<AuthStatus | null>(null);
  const [tab, setTab] = useState<TabId>(initialRoute.current.tab);
  const [strengthSubTab, setStrengthSubTab] = useState<StrengthSubTab>(
    initialRoute.current.strengthSubTab
  );
  const [channelSubTab, setChannelSubTab] = useState<ChannelSubTab>(
    initialRoute.current.channelSubTab
  );
  const [channelTopic, setChannelTopic] = useState<string>(initialRoute.current.channelTopic);
  const syncingPopstateRef = useRef(false);
  const [includeScratch, setIncludeScratch] = useState(false);
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);

  const [bmMode, setBmMode] = useState('1v1');
  const [bmSuiteId, setBmSuiteId] = useState('');
  const [bmScope, setBmScope] = useState<'selected' | 'all'>('selected');

  const [focusedAlert, setFocusedAlert] = useState<AlertEvent | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [alertsOpen, setAlertsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsOverride, setSettingsOverride] = useState<ServerSettings | null>(null);
  const [dismissedError, setDismissedError] = useState<string | null>(null);

  const isAuthed = Boolean(auth?.authenticated);

  // Dedicated Web Worker SSE sync bridge with BroadcastChannel multi-tab leader election
  const syncStatus = useSyncBridge(queryClient, isAuthed);

  const checkAuth = useCallback(async () => {
    try {
      const st = await api.getAuthStatus();
      setAuth(st);
    } catch {
      // Wait for user retry / login
    }
  }, []);

  useEffect(() => {
    checkAuth();
  }, [checkAuth]);

  // Keep browser URL in sync with active tab / sub-tab / channel topic so page refresh restores exact view
  useEffect(() => {
    if (typeof window === 'undefined') return;
    if (syncingPopstateRef.current) {
      syncingPopstateRef.current = false;
      return;
    }
    const nextUrl = buildRouteUrl(tab, strengthSubTab, channelSubTab, channelTopic);
    const curUrl = `${window.location.pathname}${window.location.search}`;
    if (curUrl !== nextUrl) {
      if (window.location.pathname === '/' || window.location.pathname === nextUrl.split('?')[0]) {
        window.history.replaceState(null, '', nextUrl);
      } else {
        window.history.pushState(null, '', nextUrl);
      }
    }
  }, [tab, strengthSubTab, channelSubTab, channelTopic]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onPopState = () => {
      syncingPopstateRef.current = true;
      const parsed = parseRouteFromLocation();
      setTab(parsed.tab);
      setStrengthSubTab(parsed.strengthSubTab);
      setChannelSubTab(parsed.channelSubTab);
      if (parsed.channelTopic) {
        setChannelTopic(parsed.channelTopic);
      }
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  // --- Synchronized TanStack Queries (IndexedDB-persisted + ETag/304 + Worker SSE invalidated) ---
  const runsQuery = useQuery({
    queryKey: ['runs', includeScratch],
    queryFn: () => api.listRuns(includeScratch),
    enabled: isAuthed,
    staleTime: syncStatus.live ? 60_000 : 15_000,
  });

  const runs = runsQuery.data?.runs ?? [];
  const runsLoaded = runsQuery.isFetched || runs.length > 0;
  const scratchHiddenCount = runsQuery.data?.scratch_hidden_count ?? 0;
  const hasActiveRun = useMemo(
    () => runs.some((r) => r.effective_status === 'running'),
    [runs]
  );

  // Keep selectedRunIds valid without ever allocating a new array when contents match
  useEffect(() => {
    if (!runsQuery.data) return;
    const available = runsQuery.data.runs;
    setSelectedRunIds((prev) => {
      const valid = prev.filter((id) => available.some((r) => r.run_id === id));
      const next = valid.length > 0 ? valid : available.length > 0 ? [available[0].run_id] : [];
      if (next.length === prev.length && next.every((id, i) => id === prev[i])) {
        return prev;
      }
      return next;
    });
  }, [runsQuery.data]);

  const alertsQuery = useQuery({
    queryKey: ['alerts'],
    queryFn: () => api.listAlertEvents(false),
    enabled: isAuthed,
    staleTime: syncStatus.live ? 60_000 : 15_000,
  });

  const alertRulesQuery = useQuery({
    queryKey: ['alertRules'],
    queryFn: () => api.listAlertRules(),
    enabled: isAuthed && alertsOpen,
    staleTime: 5 * 60_000,
  });

  const settingsQuery = useQuery({
    queryKey: ['settings'],
    queryFn: () => api.getSettings(),
    enabled: isAuthed && settingsOpen,
    staleTime: 60_000,
  });

  const selectedKey = selectedRunIds.join(',');
  const maxPts = typeof window !== 'undefined' && window.innerWidth <= 680 ? 400 : 1200;

  const compareQuery = useQuery({
    queryKey: ['compare', selectedKey, maxPts],
    queryFn: () => api.compareRuns(selectedRunIds, maxPts),
    enabled: isAuthed && tab === 'training' && selectedRunIds.length > 0,
    placeholderData: keepPreviousData,
    staleTime: syncStatus.live ? (hasActiveRun ? 30_000 : Infinity) : 15_000,
  });

  const leagueQuery = useQuery({
    queryKey: ['league', selectedKey],
    queryFn: () => api.compareLeague(selectedRunIds),
    enabled: isAuthed && (tab === 'training' || tab === 'strength') && selectedRunIds.length > 0,
    placeholderData: keepPreviousData,
    staleTime: syncStatus.live ? (hasActiveRun ? 30_000 : Infinity) : 15_000,
  });

  const effBmScope = selectedRunIds.length > 0 ? bmScope : 'all';
  const benchmarksQuery = useQuery({
    queryKey: ['benchmarks', bmMode, bmSuiteId, effBmScope === 'selected' ? selectedKey : 'all'],
    queryFn: () =>
      api.getBenchmarks({
        mode: bmMode,
        suiteId: bmSuiteId,
        runIds: effBmScope === 'selected' ? selectedRunIds : undefined,
      }),
    enabled: isAuthed && tab === 'strength',
    placeholderData: keepPreviousData,
    staleTime: syncStatus.live ? Infinity : 30_000,
  });

  const lineageQuery = useQuery({
    queryKey: ['lineage', includeScratch, bmMode],
    queryFn: () => api.getLineage(includeScratch, bmMode),
    enabled: isAuthed && tab === 'lineage',
    placeholderData: keepPreviousData,
    staleTime: syncStatus.live ? Infinity : 30_000,
  });

  // Handle 401 session expiry from any query cleanly
  useEffect(() => {
    const errors = [
      runsQuery.error,
      alertsQuery.error,
      compareQuery.error,
      leagueQuery.error,
      benchmarksQuery.error,
      lineageQuery.error,
    ];
    const isUnauth = errors.some(
      (e) => e && (e as Error & { status?: number }).status === 401
    );
    if (isUnauth && isAuthed) {
      setAuth((prev) => (prev ? { ...prev, authenticated: false } : prev));
    }
  }, [
    isAuthed,
    runsQuery.error,
    alertsQuery.error,
    compareQuery.error,
    leagueQuery.error,
    benchmarksQuery.error,
    lineageQuery.error,
  ]);

  // Safety fallback polling ONLY when Sync Worker SSE is disconnected (zero blind polling while live!)
  useEffect(() => {
    if (!isAuthed || syncStatus.live) return;
    const intervalMs = tab === 'channel' ? 60_000 : hasActiveRun ? 20_000 : 60_000;
    const timer = window.setInterval(() => {
      if (typeof document !== 'undefined' && document.hidden) return;
      void queryClient.invalidateQueries({ queryKey: ['runs'] });
      void queryClient.invalidateQueries({ queryKey: ['alerts'] });
      if (tab === 'training') {
        void queryClient.invalidateQueries({ queryKey: ['compare'] });
        void queryClient.invalidateQueries({ queryKey: ['league'] });
      } else if (tab === 'strength') {
        void queryClient.invalidateQueries({ queryKey: ['benchmarks'] });
        void queryClient.invalidateQueries({ queryKey: ['league'] });
      } else if (tab === 'lineage') {
        void queryClient.invalidateQueries({ queryKey: ['lineage'] });
      }
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [isAuthed, syncStatus.live, tab, hasActiveRun, queryClient]);

  const handleManualRefresh = useCallback(() => {
    setDismissedError(null);
    void queryClient.invalidateQueries({ queryKey: ['runs'] });
    void queryClient.invalidateQueries({ queryKey: ['alerts'] });
    if (tab === 'training') {
      void queryClient.invalidateQueries({ queryKey: ['compare'] });
      void queryClient.invalidateQueries({ queryKey: ['league'] });
    } else if (tab === 'strength') {
      void queryClient.invalidateQueries({ queryKey: ['benchmarks'] });
      void queryClient.invalidateQueries({ queryKey: ['league'] });
    } else if (tab === 'lineage') {
      void queryClient.invalidateQueries({ queryKey: ['lineage'] });
    }
  }, [queryClient, tab]);

  const handleToggleMulti = (runId: string) => {
    setSelectedRunIds((prev) => {
      if (prev.includes(runId)) {
        return prev.length > 1 ? prev.filter((x) => x !== runId) : prev;
      }
      if (prev.length >= 4) return [...prev.slice(1), runId];
      return [...prev, runId];
    });
  };

  const handleJumpToAlert = (ev: AlertEvent) => {
    setSelectedRunIds([ev.run_id]);
    setFocusedAlert(ev);
    setTab('training');
  };

  if (auth && auth.ui_auth_enabled && !auth.authenticated) {
    return <LoginGate onAuthenticated={checkAuth} />;
  }

  const compareData = compareQuery.data ?? null;
  const leagueCompare = leagueQuery.data ?? null;
  const benchmarks = benchmarksQuery.data ?? null;
  const lineage = lineageQuery.data ?? null;
  const settings = settingsOverride ?? settingsQuery.data ?? null;
  const alertEvents = alertsQuery.data?.events ?? [];
  const alertRules = alertRulesQuery.data?.rules ?? [];
  const unreadAlerts = alertsQuery.data?.unread_count ?? 0;

  const loading =
    (tab === 'training' && compareQuery.isFetching) ||
    (tab === 'strength' && benchmarksQuery.isFetching) ||
    (tab === 'lineage' && lineageQuery.isFetching);

  const activeErrorObj =
    (tab === 'training' ? compareQuery.error : null) ??
    (tab === 'strength' ? benchmarksQuery.error : null) ??
    (tab === 'lineage' ? lineageQuery.error : null) ??
    runsQuery.error ??
    null;
  const rawErrorMsg = activeErrorObj instanceof Error ? activeErrorObj.message : null;
  const errorBanner = rawErrorMsg && rawErrorMsg !== dismissedError ? rawErrorMsg : null;

  const lastSyncedAt =
    (tab === 'training' ? compareData?.synced_at : null) ??
    (tab === 'strength' ? benchmarks?.synced_at : null) ??
    (tab === 'lineage' ? lineage?.synced_at : null) ??
    runsQuery.data?.synced_at ??
    null;

  const primaryRun = runs.find((r) => r.run_id === selectedRunIds[0]);
  const pickerLabel =
    selectedRunIds.length === 0
      ? 'No Runs'
      : selectedRunIds.length === 1
        ? primaryRun?.display_name ?? selectedRunIds[0]
        : `${selectedRunIds.length} Runs Compared`;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-mark">
            <span className="brand-tick" />
            <div className="brand-wordmark">
              AGUD<span>O</span>
            </div>
          </div>

          <nav className="nav-tabs desktop-only-nav" aria-label="Views">
            <button
              type="button"
              className={`nav-tab ${tab === 'training' ? 'active' : ''}`}
              onClick={() => setTab('training')}
            >
              Training
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === 'strength' ? 'active' : ''}`}
              onClick={() => setTab('strength')}
            >
              Strength
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === 'lineage' ? 'active' : ''}`}
              onClick={() => setTab('lineage')}
            >
              Lineage
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === 'channel' ? 'active' : ''}`}
              onClick={() => setTab('channel')}
            >
              Channel
            </button>
          </nav>
        </div>

        <div className="topbar-right">
          <button
            type="button"
            className={`btn-control run-picker-btn ${selectedRunIds.length > 1 ? 'active' : ''}`}
            onClick={() => setPickerOpen(true)}
            aria-label="Open run selector"
            title={pickerLabel}
          >
            <span className="mono run-picker-label">{pickerLabel}</span>
            <span className="dim-text" style={{ flexShrink: 0 }}>▾</span>
          </button>

          <button
            type="button"
            className="sync-stamp sync-stamp-btn"
            title={
              syncStatus.live
                ? `Live sync worker connected (${syncStatus.isLeader ? 'leader' : 'shared'}, rev ${syncStatus.rev}) — tap to refresh`
                : 'Sync worker reconnecting (fallback active) — tap to refresh'
            }
            onClick={handleManualRefresh}
            disabled={loading}
          >
            <span
              className={`channel-live-dot ${syncStatus.live ? 'live' : 'polling'}`}
              style={{ marginRight: '5px', verticalAlign: 'middle' }}
              aria-hidden="true"
            />
            <span className="desktop-only-inline">Synced </span>
            {formatSyncClock(lastSyncedAt)}
          </button>

          <button
            type="button"
            className="btn-control desktop-only-btn"
            onClick={handleManualRefresh}
            disabled={loading}
          >
            Refresh
          </button>

          <button
            type="button"
            className={`btn-control topbar-alerts-btn ${unreadAlerts > 0 ? 'active' : ''}`}
            onClick={() => setAlertsOpen(true)}
            aria-label="Alerts"
          >
            <span className="topbar-btn-text">Alerts</span>
            {unreadAlerts > 0 && <span className="alert-count-chip">{unreadAlerts}</span>}
          </button>

          <button
            type="button"
            className="btn-control topbar-settings-btn"
            onClick={() => setSettingsOpen(true)}
            aria-label="Settings"
          >
            <span className="desktop-only-inline">Settings</span>
            <span className="mobile-only-inline" aria-hidden="true">⚙</span>
          </button>
        </div>
      </header>

      <main className="main-content">
        {errorBanner && (
          <div className="status-bar error">
            <span>{errorBanner}</span>
            <button
              type="button"
              className="btn-control"
              onClick={() => setDismissedError(errorBanner)}
            >
              Dismiss
            </button>
          </div>
        )}

        {tab === 'training' && (
          <TrainingView
            compareData={compareData}
            leagueCompare={leagueCompare}
            selectedRunIds={selectedRunIds}
            runsLoaded={runsLoaded}
            totalRunCount={runs.length}
            primaryRunName={primaryRun?.display_name ?? selectedRunIds[0] ?? ''}
            errorBanner={errorBanner}
            focusedAlert={focusedAlert}
            unreadAlerts={unreadAlerts}
            onClearFocusedAlert={() => setFocusedAlert(null)}
            onRemoveRun={(rid) =>
              setSelectedRunIds((prev) =>
                prev.length > 1 ? prev.filter((x) => x !== rid) : prev
              )
            }
            onOpenPicker={() => setPickerOpen(true)}
            onOpenAlerts={() => setAlertsOpen(true)}
            onRetry={handleManualRefresh}
            loading={loading}
          />
        )}

        {tab === 'strength' && (
          <StrengthView
            subTab={strengthSubTab}
            onSubTabChange={setStrengthSubTab}
            benchmarks={benchmarks}
            leagueCompare={leagueCompare}
            runs={runs}
            selectedRunIds={selectedRunIds}
            mode={bmMode}
            onModeChange={(m) => {
              setBmMode(m);
              setBmSuiteId('');
            }}
            suiteId={bmSuiteId}
            onSuiteChange={setBmSuiteId}
            scope={bmScope}
            onScopeChange={setBmScope}
            onRemoveRun={(rid) =>
              setSelectedRunIds((prev) =>
                prev.length > 1 ? prev.filter((x) => x !== rid) : prev
              )
            }
            onOpenPicker={() => setPickerOpen(true)}
            loading={loading}
          />
        )}

        {tab === 'lineage' && (
          <LineageView
            lineage={lineage}
            selectedRunIds={selectedRunIds}
            onToggleRunSelect={handleToggleMulti}
            onCompareInTraining={() => setTab('training')}
            onCompareInBenchmarks={() => {
              setBmScope('selected');
              setStrengthSubTab('gauntlet');
              setTab('strength');
            }}
            loading={loading}
          />
        )}

        {tab === 'channel' && (
          <ChannelView
            subTab={channelSubTab}
            onSubTabChange={setChannelSubTab}
            activeTopic={channelTopic}
            onTopicChange={setChannelTopic}
          />
        )}
      </main>

      {/* Mobile Fixed Bottom Navigation (<= 680px) */}
      <nav className="mobile-bottom-nav" aria-label="Mobile Navigation">
        <button
          type="button"
          className={`mobile-nav-item ${tab === 'training' ? 'active' : ''}`}
          onClick={() => setTab('training')}
        >
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
            <polyline points="2,14 6.5,9 10.5,11.5 18,4.5" />
            <line x1="2" y1="17" x2="18" y2="17" />
          </svg>
          <span>Training</span>
        </button>
        <button
          type="button"
          className={`mobile-nav-item ${tab === 'strength' ? 'active' : ''}`}
          onClick={() => setTab('strength')}
        >
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
            <path d="M10 2.5L16.5 5.5V10.5C16.5 14.3 13.7 16.9 10 18C6.3 16.9 3.5 14.3 3.5 10.5V5.5L10 2.5Z" />
          </svg>
          <span>Strength</span>
        </button>
        <button
          type="button"
          className={`mobile-nav-item ${tab === 'lineage' ? 'active' : ''}`}
          onClick={() => setTab('lineage')}
        >
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
            <circle cx="4.5" cy="10" r="2.2" />
            <circle cx="15.5" cy="5" r="2.2" />
            <circle cx="15.5" cy="15" r="2.2" />
            <path d="M6.7 10H10.5C11.8 10 11.8 5 13.3 5M10.5 10C11.8 10 11.8 15 13.3 15" />
          </svg>
          <span>Lineage</span>
        </button>
        <button
          type="button"
          className={`mobile-nav-item ${tab === 'channel' ? 'active' : ''}`}
          onClick={() => setTab('channel')}
        >
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
            <path d="M3.5 4.5H16.5V13.5H8.5L4.5 16.5V13.5H3.5V4.5Z" />
          </svg>
          <span>Channel</span>
        </button>
      </nav>

      <RunPickerDrawer
        open={pickerOpen}
        runs={runs}
        selectedRunIds={selectedRunIds}
        includeScratch={includeScratch}
        scratchHiddenCount={scratchHiddenCount}
        onToggleScratch={setIncludeScratch}
        onSelectSingle={(rid) => {
          setSelectedRunIds([rid]);
          setFocusedAlert(null);
        }}
        onToggleMulti={handleToggleMulti}
        onClose={() => setPickerOpen(false)}
      />

      <AlertsDrawer
        open={alertsOpen}
        events={alertEvents}
        rules={alertRules}
        runs={runs}
        onClose={() => setAlertsOpen(false)}
        onJumpToAlert={handleJumpToAlert}
        onRefreshAlerts={() => {
          void queryClient.invalidateQueries({ queryKey: ['alerts'] });
          void queryClient.invalidateQueries({ queryKey: ['alertRules'] });
          void queryClient.invalidateQueries({ queryKey: ['runs'] });
          if (tab === 'training') {
            void queryClient.invalidateQueries({ queryKey: ['compare'] });
          }
        }}
      />

      <SettingsDrawer
        open={settingsOpen}
        settings={settings}
        onClose={() => setSettingsOpen(false)}
        onSaved={(updated) => {
          setSettingsOverride(updated);
          void queryClient.invalidateQueries({ queryKey: ['benchmarks'] });
          void queryClient.invalidateQueries({ queryKey: ['lineage'] });
        }}
        onLogout={async () => {
          await api.logout();
          await clearEtagCache();
          await clearPersistedQueryCache();
          queryClient.clear();
          setSettingsOverride(null);
          setSettingsOpen(false);
          checkAuth();
        }}
      />
    </div>
  );
};
