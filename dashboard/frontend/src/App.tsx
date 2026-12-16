import React, { useCallback, useEffect, useRef, useState } from 'react';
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
import type {
  AlertEvent,
  AlertRule,
  AuthStatus,
  BenchmarksResponse,
  ChannelSubTab,
  CompareRunsResponse,
  LeagueCompareResponse,
  LineageResponse,
  RunListItem,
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
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [runsLoaded, setRunsLoaded] = useState(false);
  const [scratchHiddenCount, setScratchHiddenCount] = useState(0);
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);
  const tabReqSeqRef = useRef(0);

  const [compareData, setCompareData] = useState<CompareRunsResponse | null>(null);
  const [leagueCompare, setLeagueCompare] = useState<LeagueCompareResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [lineage, setLineage] = useState<LineageResponse | null>(null);
  const [settings, setSettings] = useState<ServerSettings | null>(null);

  const [bmMode, setBmMode] = useState('1v1');
  const [bmSuiteId, setBmSuiteId] = useState('');
  const [bmScope, setBmScope] = useState<'selected' | 'all'>('selected');

  const [alertEvents, setAlertEvents] = useState<AlertEvent[]>([]);
  const [alertRules, setAlertRules] = useState<AlertRule[]>([]);
  const [unreadAlerts, setUnreadAlerts] = useState(0);
  const [focusedAlert, setFocusedAlert] = useState<AlertEvent | null>(null);

  const [pickerOpen, setPickerOpen] = useState(false);
  const [alertsOpen, setAlertsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [lastSyncedAt, setLastSyncedAt] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const checkAuth = useCallback(async () => {
    try {
      const st = await api.getAuthStatus();
      setAuth(st);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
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
      // Replace on initial root '/' normalization or topic query tweak; push on deliberate view navigation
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

  const loadSettings = useCallback(async () => {
    if (!auth?.authenticated) return;
    try {
      const cfgRes = await api.getSettings();
      setSettings(cfgRes);
    } catch {
      // Non-blocking: settings drawer will retry when opened
    }
  }, [auth?.authenticated]);

  useEffect(() => {
    if (auth?.authenticated) {
      loadSettings();
    }
  }, [auth?.authenticated, loadSettings]);

  useEffect(() => {
    if (settingsOpen && auth?.authenticated) {
      loadSettings();
    }
  }, [settingsOpen, auth?.authenticated, loadSettings]);

  const loadRunsAndAlerts = useCallback(async () => {
    if (!auth?.authenticated) return;
    const [runsRes, evRes, rulesRes] = await Promise.allSettled([
      api.listRuns(includeScratch),
      api.listAlertEvents(false),
      api.listAlertRules(),
    ]);

    const unauthorized = [runsRes, evRes, rulesRes].some(
      (r) => r.status === 'rejected' && (r.reason as Error & { status?: number })?.status === 401
    );
    if (unauthorized) {
      setAuth((prev) => (prev ? { ...prev, authenticated: false } : prev));
      return;
    }

    if (runsRes.status === 'fulfilled') {
      const data = runsRes.value;
      setRuns(data.runs);
      setRunsLoaded(true);
      setScratchHiddenCount(data.scratch_hidden_count);
      setLastSyncedAt(data.synced_at);
      setErrorBanner(null);

      setSelectedRunIds((prev) => {
        const valid = prev.filter((id) => data.runs.some((r) => r.run_id === id));
        if (valid.length > 0) return valid;
        return data.runs.length > 0 ? [data.runs[0].run_id] : [];
      });
    } else {
      setRunsLoaded(true);
      const msg = runsRes.reason instanceof Error ? runsRes.reason.message : String(runsRes.reason);
      setErrorBanner(msg);
    }

    if (evRes.status === 'fulfilled') {
      setAlertEvents(evRes.value.events);
      setUnreadAlerts(evRes.value.unread_count);
    }
    if (rulesRes.status === 'fulfilled') {
      setAlertRules(rulesRes.value.rules);
    }
  }, [auth?.authenticated, includeScratch]);

  useEffect(() => {
    loadRunsAndAlerts();
  }, [loadRunsAndAlerts]);

  const loadActiveTab = useCallback(async () => {
    if (!auth?.authenticated) return;
    const reqSeq = ++tabReqSeqRef.current;
    setLoading(true);
    try {
      if (tab === 'training') {
        if (selectedRunIds.length === 0) {
          setCompareData(null);
          return;
        }
        // Keep mobile payloads fast (400 pts > 1px/pt on 330px mobile charts) and never block on league fetch
        const maxPts = typeof window !== 'undefined' && window.innerWidth <= 680 ? 400 : 1200;
        const leaguePromise = api.compareLeague(selectedRunIds);
        const cmpData = await api.compareRuns(selectedRunIds, maxPts);
        if (tabReqSeqRef.current !== reqSeq) return;
        setCompareData(cmpData);
        setLastSyncedAt(cmpData.synced_at);
        setErrorBanner(null);
        leaguePromise
          .then((lgData) => {
            if (tabReqSeqRef.current === reqSeq) setLeagueCompare(lgData);
          })
          .catch(() => {
            // Non-blocking: Training view renders cleanly even if Zoo snapshot lookup is slow/unavailable
          });
      } else if (tab === 'strength') {
        const effScope = selectedRunIds.length > 0 ? bmScope : 'all';
        const [bmRes, lgRes] = await Promise.allSettled([
          api.getBenchmarks({
            mode: bmMode,
            suiteId: bmSuiteId,
            runIds: effScope === 'selected' ? selectedRunIds : undefined,
          }),
          selectedRunIds.length > 0 ? api.compareLeague(selectedRunIds) : Promise.resolve(null),
        ]);
        if (tabReqSeqRef.current !== reqSeq) return;
        if (bmRes.status === 'fulfilled') {
          setBenchmarks(bmRes.value);
          setLastSyncedAt(bmRes.value.synced_at);
          setErrorBanner(null);
        } else {
          throw bmRes.reason;
        }
        if (lgRes.status === 'fulfilled') {
          setLeagueCompare(lgRes.value);
        }
      } else if (tab === 'lineage') {
        const res = await api.getLineage(includeScratch, bmMode);
        if (tabReqSeqRef.current !== reqSeq) return;
        setLineage(res);
        setLastSyncedAt(res.synced_at);
        setErrorBanner(null);
      }
    } catch (err) {
      if (tabReqSeqRef.current === reqSeq) {
        setErrorBanner(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (tabReqSeqRef.current === reqSeq) {
        setLoading(false);
      }
    }
  }, [auth?.authenticated, tab, selectedRunIds, bmMode, bmSuiteId, bmScope, includeScratch]);

  useEffect(() => {
    loadActiveTab();
  }, [loadActiveTab]);

  // Quiet background polling (10s)
  useEffect(() => {
    if (!auth?.authenticated) return;
    const timer = window.setInterval(() => {
      loadRunsAndAlerts();
      loadActiveTab();
    }, 10000);
    return () => window.clearInterval(timer);
  }, [auth?.authenticated, loadRunsAndAlerts, loadActiveTab]);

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
            title="Tap to refresh telemetry"
            onClick={() => {
              loadRunsAndAlerts();
              loadActiveTab();
            }}
            disabled={loading}
          >
            <span className="desktop-only-inline">Synced </span>
            {formatSyncClock(lastSyncedAt)}
          </button>

          <button
            type="button"
            className="btn-control desktop-only-btn"
            onClick={() => {
              loadRunsAndAlerts();
              loadActiveTab();
            }}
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
            <button type="button" className="btn-control" onClick={() => setErrorBanner(null)}>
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
            onRetry={loadActiveTab}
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
          loadRunsAndAlerts();
          if (tab === 'training') loadActiveTab();
        }}
      />

      <SettingsDrawer
        open={settingsOpen}
        settings={settings}
        onClose={() => setSettingsOpen(false)}
        onSaved={(updated) => setSettings(updated)}
        onLogout={async () => {
          await api.logout();
          setSettingsOpen(false);
          checkAuth();
        }}
      />
    </div>
  );
};
