import React, { useMemo } from 'react';
import {
  RUN_PALETTE,
  formatInteger,
  formatPct,
  formatSteps,
  shortOpponentName,
} from '../format';
import type {
  BenchmarksResponse,
  LeagueCompareResponse,
  RunListItem,
  StrengthSubTab,
} from '../types';
import { BenchmarksView } from './BenchmarksView';
import { LeagueView } from './LeagueView';

interface StrengthViewProps {
  subTab: StrengthSubTab;
  onSubTabChange: (sub: StrengthSubTab) => void;
  benchmarks: BenchmarksResponse | null;
  leagueCompare: LeagueCompareResponse | null;
  runs: RunListItem[];
  selectedRunIds: string[];
  mode: string;
  onModeChange: (m: string) => void;
  suiteId: string;
  onSuiteChange: (s: string) => void;
  scope: 'selected' | 'all';
  onScopeChange: (s: 'selected' | 'all') => void;
  onRemoveRun: (runId: string) => void;
  onOpenPicker: () => void;
  loading: boolean;
}

export const StrengthView: React.FC<StrengthViewProps> = ({
  subTab,
  onSubTabChange,
  benchmarks,
  leagueCompare,
  runs,
  selectedRunIds,
  mode,
  onModeChange,
  suiteId,
  onSuiteChange,
  scope,
  onScopeChange,
  onRemoveRun,
  onOpenPicker,
  loading,
}) => {
  const isMulti = selectedRunIds.length > 1;
  const runById = useMemo(() => new Map(runs.map((r) => [r.run_id, r])), [runs]);
  const primaryRunId = selectedRunIds[0] ?? '';

  // Primary evaluated model for the pinned Strength Summary Strip
  const summaryStats = useMemo(() => {
    const lb = (benchmarks?.leaderboard ?? []).filter((m) => !m.is_anchor);
    const primaryModel =
      (primaryRunId ? lb.find((m) => m.run_id === primaryRunId) : undefined) ?? lb[0];

    const ciHalf =
      primaryModel && primaryModel.lower_95 != null && primaryModel.upper_95 != null
        ? (primaryModel.upper_95 - primaryModel.lower_95) / 2
        : null;

    const rippleAnchor = (benchmarks?.anchors ?? []).find((a) =>
      a.name.toLowerCase().includes('ripple')
    );
    const rippleCell =
      primaryModel && rippleAnchor
        ? primaryModel.anchor_winrates[rippleAnchor.policy_hash]
        : undefined;

    const primaryLeague = primaryRunId ? leagueCompare?.runs[primaryRunId] : undefined;
    const entries = primaryLeague?.entries ?? [];
    let activeCount = 0;
    let dominatedCount = 0;
    let untestedCount = 0;
    let hardestOpp: { id: string; kind: string; wr: number } | null = null;

    for (const e of entries) {
      if (e.status === 'untested' || e.ema_winrate == null) {
        untestedCount += 1;
      } else {
        if (e.ema_winrate >= 0.7) dominatedCount += 1;
        else activeCount += 1;
        if (hardestOpp === null || e.ema_winrate < hardestOpp.wr) {
          hardestOpp = { id: e.entry_id, kind: e.kind, wr: e.ema_winrate };
        }
      }
    }

    return {
      primaryModel,
      ciHalf,
      rippleCell,
      rippleElo: rippleAnchor?.elo ?? null,
      primaryLeague,
      activeCount,
      dominatedCount,
      untestedCount,
      hardestOpp,
    };
  }, [benchmarks, leagueCompare, primaryRunId]);

  const modes = benchmarks?.modes?.length ? benchmarks.modes : ['1v1'];
  const h2hCount = benchmarks?.h2h?.length ?? 0;
  const zooSize = summaryStats.primaryLeague?.summary.zoo_size ?? leagueCompare?.opponents.length ?? 0;
  const diagCount = benchmarks?.diag_summaries?.length ?? 0;

  return (
    <>
      {/* Multi-run selected strip */}
      {isMulti && (
        <div className="section-toolbar">
          <div className="run-pills-bar">
            {selectedRunIds.map((rid, idx) => {
              const r = runById.get(rid);
              return (
                <span key={rid} className="run-pill">
                  <span
                    className="run-pill-swatch"
                    style={{ backgroundColor: RUN_PALETTE[idx % RUN_PALETTE.length] }}
                  />
                  <span className="mono">{r?.display_name ?? rid}</span>
                  {r?.effective_status && (
                    <span className={`status-chip ${r.effective_status}`}>
                      {r.effective_status}
                    </span>
                  )}
                  <button
                    type="button"
                    className="run-pill-remove"
                    onClick={() => onRemoveRun(rid)}
                    title="Remove from comparison"
                  >
                    ×
                  </button>
                </span>
              );
            })}
          </div>
          <button type="button" className="btn-control" onClick={onOpenPicker}>
            Edit Comparison
          </button>
        </div>
      )}

      {/* Pinned Mode, Scope & Sub-View Controls */}
      <div className="section-toolbar">
        <div className="toolbar-group">
          <div className="segmented" role="group" aria-label="Strength sub-view">
            <button
              type="button"
              className={`seg-btn ${subTab === 'gauntlet' ? 'active' : ''}`}
              onClick={() => onSubTabChange('gauntlet')}
            >
              Gauntlet{h2hCount > 0 ? ` (${h2hCount})` : ''}
            </button>
            <button
              type="button"
              className={`seg-btn ${subTab === 'zoo' ? 'active' : ''}`}
              onClick={() => onSubTabChange('zoo')}
            >
              Zoo / PFSP{zooSize > 0 ? ` (${zooSize})` : ''}
            </button>
            <button
              type="button"
              className={`seg-btn ${subTab === 'mechanics' ? 'active' : ''}`}
              onClick={() => onSubTabChange('mechanics')}
            >
              Mechanics{diagCount > 0 ? ` (${diagCount})` : ''}
            </button>
          </div>

          <div className="segmented" role="group" aria-label="Game Mode">
            {modes.map((m) => (
              <button
                key={m}
                type="button"
                className={`seg-btn ${mode === m ? 'active' : ''}`}
                onClick={() => onModeChange(m)}
              >
                {m}
              </button>
            ))}
          </div>

          {subTab !== 'zoo' && (
            <div className="segmented" role="group" aria-label="Model Scope">
              <button
                type="button"
                className={`seg-btn ${scope === 'selected' ? 'active' : ''}`}
                disabled={selectedRunIds.length === 0}
                onClick={() => onScopeChange('selected')}
              >
                Selected ({selectedRunIds.length})
              </button>
              <button
                type="button"
                className={`seg-btn ${scope === 'all' ? 'active' : ''}`}
                onClick={() => onScopeChange('all')}
              >
                All Models
              </button>
            </div>
          )}
        </div>

        {subTab !== 'zoo' && (benchmarks?.suites ?? []).length > 0 && (
          <select
            className="select-control"
            value={suiteId}
            onChange={(e) => onSuiteChange(e.target.value)}
            aria-label="Filter by Gauntlet suite"
          >
            <option value="">All Suites (Unified B-T)</option>
            {(benchmarks?.suites ?? []).map((s) => (
              <option key={s} value={s}>
                Suite: {s}
              </option>
            ))}
          </select>
        )}
      </div>

      {/* Pinned 4-Tile Strength Summary Strip (4-col desktop, 2x2 mobile) */}
      <div className="bm-stats-4">
        <div className="kpi-card">
          <div className="kpi-label">
            <span>B-T Elo ({mode})</span>
            {summaryStats.primaryModel?.step ? (
              <span className="dim-text mono">{formatSteps(summaryStats.primaryModel.step)}</span>
            ) : null}
          </div>
          <div className="kpi-value">
            {summaryStats.primaryModel?.elo != null
              ? Math.round(summaryStats.primaryModel.elo).toLocaleString()
              : '—'}
            {summaryStats.ciHalf != null && summaryStats.ciHalf > 0 && (
              <span className="muted-text" style={{ fontSize: '13px', fontWeight: 500 }}>
                {' '}±{Math.round(summaryStats.ciHalf)}
              </span>
            )}
          </div>
          <div className="kpi-meta">
            <span className="mono truncate-inline" title={summaryStats.primaryModel?.name}>
              {summaryStats.primaryModel?.name ?? 'No eval yet'}
            </span>
            {summaryStats.primaryModel?.mean_anchor_winrate != null && (
              <span>Mean {formatPct(summaryStats.primaryModel.mean_anchor_winrate, 0, true)}</span>
            )}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>Held-Out Ripple</span>
            {summaryStats.rippleElo != null && (
              <span className="dim-text mono">{Math.round(summaryStats.rippleElo)}</span>
            )}
          </div>
          <div className="kpi-value">
            {summaryStats.rippleCell?.winrate != null
              ? formatPct(summaryStats.rippleCell.winrate, 1, true)
              : '—'}
          </div>
          <div className="kpi-meta">
            <span>
              {summaryStats.rippleCell && summaryStats.rippleCell.games > 0
                ? `${summaryStats.rippleCell.games}g · ${summaryStats.rippleCell.goals_for}–${summaryStats.rippleCell.goals_against}`
                : 'OOD generalization'}
            </span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Mean Zoo WR</div>
          <div className="kpi-value">
            {formatPct(summaryStats.primaryLeague?.summary.mean_winrate ?? null, 1, true)}
          </div>
          <div className="kpi-meta">
            <span>Pool {formatInteger(summaryStats.primaryLeague?.summary.zoo_size ?? null)}</span>
            <span>
              {summaryStats.primaryLeague
                ? `${formatInteger(summaryStats.primaryLeague.summary.total_goals_for)}–${formatInteger(summaryStats.primaryLeague.summary.total_goals_against)}`
                : '—'}
            </span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">PFSP Balance</div>
          <div className="kpi-value" style={{ fontSize: '16px' }}>
            {summaryStats.hardestOpp ? (
              <span className="truncate-inline" title={summaryStats.hardestOpp.id}>
                {shortOpponentName(summaryStats.hardestOpp.id, {
                  kind: summaryStats.hardestOpp.kind,
                  currentRunId: primaryRunId,
                  currentDisplayName: summaryStats.primaryLeague?.display_name,
                })}{' '}
                <span style={{ color: '#F59E2D' }}>
                  {formatPct(summaryStats.hardestOpp.wr, 0, true)}
                </span>
              </span>
            ) : (
              '—'
            )}
          </div>
          <div className="kpi-meta">
            <span>
              {summaryStats.activeCount} act · {summaryStats.dominatedCount} dom
              {summaryStats.untestedCount > 0 ? ` · ${summaryStats.untestedCount} new` : ''}
            </span>
          </div>
        </div>
      </div>

      {/* Active Sub-View */}
      {subTab === 'gauntlet' && (
        <BenchmarksView
          benchmarks={benchmarks}
          mode={mode}
          onModeChange={onModeChange}
          suiteId={suiteId}
          onSuiteChange={onSuiteChange}
          scope={scope}
          onScopeChange={onScopeChange}
          selectedRunIds={selectedRunIds}
          loading={loading}
          section="gauntlet"
          hideControls
        />
      )}

      {subTab === 'zoo' && (
        <LeagueView
          leagueCompare={leagueCompare}
          selectedRunIds={selectedRunIds}
          onRemoveRun={onRemoveRun}
          onOpenPicker={onOpenPicker}
          loading={loading}
          hideRunPills
        />
      )}

      {subTab === 'mechanics' && (
        <BenchmarksView
          benchmarks={benchmarks}
          mode={mode}
          onModeChange={onModeChange}
          suiteId={suiteId}
          onSuiteChange={onSuiteChange}
          scope={scope}
          onScopeChange={onScopeChange}
          selectedRunIds={selectedRunIds}
          loading={loading}
          section="mechanics"
          hideControls
        />
      )}
    </>
  );
};
