import React, { useCallback, useEffect, useState } from 'react';
import { api } from './api';
import { AlertsDrawer } from './components/AlertsDrawer';
import { BenchmarksView } from './components/BenchmarksView';
import { LeagueView } from './components/LeagueView';
import { LineageView } from './components/LineageView';
import { LoginGate } from './components/LoginGate';
import { RunPickerDrawer } from './components/RunPickerDrawer';
import { SettingsDrawer } from './components/SettingsDrawer';
import { TrainingView } from './components/TrainingView';
import { formatSyncClock } from './format';
import type {
  AlertEvent,
  AlertRule,
  AuthStatus,
  BenchmarksResponse,
  CompareRunsResponse,
  LeagueCompareResponse,
  LineageResponse,
  RunListItem,
  ServerSettings,
  TabId,
} from './types';

export const App: React.FC = () => {
  const [auth, setAuth] = useState<AuthStatus | null>(null);
  const [tab, setTab] = useState<TabId>('training');
  const [includeScratch, setIncludeScratch] = useState(false);
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [scratchHiddenCount, setScratchHiddenCount] = useState(0);
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);

  const [compareData, setCompareData] = useState<CompareRunsResponse | null>(null);
  const [leagueCompare, setLeagueCompare] = useState<LeagueCompareResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [lineage, setLineage] = useState<LineageResponse | null>(null);
  const [settings, setSettings] = useState<ServerSettings | null>(null);

  const [bmMode, setBmMode] = useState('1v1');
  const [bmSuiteId, setBmSuiteId] = useState('');
  const [bmScope, setBmScope] = useState<'selected' | 'all'>('all');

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
      setScratchHiddenCount(data.scratch_hidden_count);
      setLastSyncedAt(data.synced_at);
      setErrorBanner(null);

      setSelectedRunIds((prev) => {
        const valid = prev.filter((id) => data.runs.some((r) => r.run_id === id));
        if (valid.length > 0) return valid;
        return data.runs.length > 0 ? [data.runs[0].run_id] : [];
      });
    } else {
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
    setLoading(true);
    try {
      if (tab === 'training') {
        if (selectedRunIds.length === 0) {
          setCompareData(null);
          return;
        }
        const res = await api.compareRuns(selectedRunIds, 1200);
        setCompareData(res);
        setLastSyncedAt(res.synced_at);
      } else if (tab === 'league') {
        if (selectedRunIds.length === 0) {
          setLeagueCompare(null);
          return;
        }
        const res = await api.compareLeague(selectedRunIds);
        setLeagueCompare(res);
        setLastSyncedAt(res.synced_at);
      } else if (tab === 'benchmarks') {
        const res = await api.getBenchmarks({
          mode: bmMode,
          suiteId: bmSuiteId,
          runIds: bmScope === 'selected' ? selectedRunIds : undefined,
        });
        setBenchmarks(res);
        setLastSyncedAt(res.synced_at);
      } else if (tab === 'lineage') {
        const res = await api.getLineage(includeScratch, bmMode);
        setLineage(res);
        setLastSyncedAt(res.synced_at);
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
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

          <nav className="nav-tabs" aria-label="Views">
            <button
              type="button"
              className={`nav-tab ${tab === 'training' ? 'active' : ''}`}
              onClick={() => setTab('training')}
            >
              Training
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === 'league' ? 'active' : ''}`}
              onClick={() => setTab('league')}
            >
              League
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === 'benchmarks' ? 'active' : ''}`}
              onClick={() => setTab('benchmarks')}
            >
              Benchmarks
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === 'lineage' ? 'active' : ''}`}
              onClick={() => setTab('lineage')}
            >
              Lineage
            </button>
          </nav>
        </div>

        <div className="topbar-right">
          <button
            type="button"
            className={`btn-control ${selectedRunIds.length > 1 ? 'active' : ''}`}
            onClick={() => setPickerOpen(true)}
            aria-label="Open run selector"
          >
            <span className="mono">{pickerLabel}</span>
            <span className="dim-text">▾</span>
          </button>

          <span className="sync-stamp" title="Last completed sync">
            Synced {formatSyncClock(lastSyncedAt)}
          </span>

          <button
            type="button"
            className="btn-control"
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
            className={`btn-control ${unreadAlerts > 0 ? 'active' : ''}`}
            onClick={() => setAlertsOpen(true)}
            aria-label="Alerts"
          >
            <span>Alerts</span>
            {unreadAlerts > 0 && <span className="alert-count-chip">{unreadAlerts}</span>}
          </button>

          <button
            type="button"
            className="btn-control"
            onClick={() => setSettingsOpen(true)}
          >
            Settings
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
            selectedRunIds={selectedRunIds}
            focusedAlert={focusedAlert}
            onClearFocusedAlert={() => setFocusedAlert(null)}
            onRemoveRun={(rid) =>
              setSelectedRunIds((prev) =>
                prev.length > 1 ? prev.filter((x) => x !== rid) : prev
              )
            }
            onOpenPicker={() => setPickerOpen(true)}
            loading={loading}
          />
        )}

        {tab === 'league' && (
          <LeagueView
            leagueCompare={leagueCompare}
            selectedRunIds={selectedRunIds}
            onRemoveRun={(rid) =>
              setSelectedRunIds((prev) =>
                prev.length > 1 ? prev.filter((x) => x !== rid) : prev
              )
            }
            onOpenPicker={() => setPickerOpen(true)}
            loading={loading}
          />
        )}

        {tab === 'benchmarks' && (
          <BenchmarksView
            benchmarks={benchmarks}
            mode={bmMode}
            onModeChange={(m) => {
              setBmMode(m);
              setBmSuiteId('');
            }}
            suiteId={bmSuiteId}
            onSuiteChange={setBmSuiteId}
            scope={bmScope}
            onScopeChange={setBmScope}
            selectedRunIds={selectedRunIds}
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
              setTab('benchmarks');
            }}
            loading={loading}
          />
        )}
      </main>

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
