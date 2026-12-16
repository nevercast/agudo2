import React, { useEffect, useMemo, useState } from 'react';
import { api } from '../api';
import {
  RUN_PALETTE,
  formatInteger,
  formatPct,
  formatSteps,
  shortOpponentName,
} from '../format';
import type {
  LeagueCompareOpponent,
  LeagueCompareResponse,
  LeagueEntry,
  LeagueHistoryCompareResponse,
  LeagueResponse,
} from '../types';
import { TelemetryChart, type MultiSeriesSpec } from './TelemetryChart';

interface LeagueViewProps {
  leagueCompare: LeagueCompareResponse | null;
  selectedRunIds: string[];
  onRemoveRun: (runId: string) => void;
  onOpenPicker: () => void;
  loading: boolean;
  hideRunPills?: boolean;
}

type PoolSortKey =
  | 'ema_winrate'
  | 'pfsp_weight'
  | 'games'
  | 'goal_diff'
  | 'step'
  | 'entry_id'
  | 'kind';

type MatrixSortKey = 'shared' | 'mean_winrate' | 'entry_id' | 'kind' | `run:${string}`;

export const LeagueView: React.FC<LeagueViewProps> = ({
  leagueCompare,
  selectedRunIds,
  onRemoveRun,
  onOpenPicker,
  loading,
  hideRunPills = false,
}) => {
  const [kindFilter, setKindFilter] = useState<string>('all');
  const [sharedOnly, setSharedOnly] = useState<boolean>(false);
  const [search, setSearch] = useState<string>('');

  // Multi-run matrix sort (hardest opponent first: lowest Mean WR ascending)
  const [matrixSortKey, setMatrixSortKey] = useState<MatrixSortKey>('mean_winrate');
  const [matrixSortAsc, setMatrixSortAsc] = useState<boolean>(true);

  // Per-run PFSP detail sort & active run (hardest opponent first: lowest Agudo WR ascending)
  const [detailRunId, setDetailRunId] = useState<string>('');
  const [poolSortKey, setPoolSortKey] = useState<PoolSortKey>('ema_winrate');
  const [poolSortAsc, setPoolSortAsc] = useState<boolean>(true);

  // Opponent history curve (works for single run OR overlaid multi-run!)
  const [selectedOppId, setSelectedOppId] = useState<string | null>(null);
  const [oppHistory, setOppHistory] = useState<LeagueHistoryCompareResponse | null>(null);
  const [loadingHist, setLoadingHist] = useState(false);
  const [histXMode, setHistXMode] = useState<'steps' | 'wall'>('steps');
  const [histZoom, setHistZoom] = useState<[number, number] | null>(null);

  const activeRunIds = useMemo(() => {
    if (!leagueCompare) return [];
    return selectedRunIds.filter((id) => Boolean(leagueCompare.runs[id]));
  }, [leagueCompare, selectedRunIds]);

  const isMulti = activeRunIds.length > 1;
  const runIdsKey = activeRunIds.join(',');

  // Auto-select the first selected run that actually has zoo snapshots for the PFSP breakdown
  useEffect(() => {
    if (!leagueCompare || activeRunIds.length === 0) {
      setDetailRunId('');
      return;
    }
    const current = leagueCompare.runs[detailRunId];
    if (detailRunId && activeRunIds.includes(detailRunId) && current && current.summary.zoo_size > 0) {
      return;
    }
    const withZoo = activeRunIds.find((rid) => (leagueCompare.runs[rid]?.summary.zoo_size ?? 0) > 0);
    setDetailRunId(withZoo ?? activeRunIds[0]);
  }, [leagueCompare, activeRunIds, detailRunId]);

  // Clear opponent selection if it no longer exists in the compared pools
  useEffect(() => {
    if (!selectedOppId || !leagueCompare) return;
    const exists = leagueCompare.opponents.some((o) => o.entry_id === selectedOppId);
    if (!exists) {
      setSelectedOppId(null);
      setOppHistory(null);
      setHistZoom(null);
    }
  }, [leagueCompare, selectedOppId]);

  // Latest iteration stamp to re-fetch open opponent curve during background polling
  const latestIterStamp = useMemo(() => {
    if (!leagueCompare) return '';
    return activeRunIds
      .map((rid) => `${rid}:${leagueCompare.runs[rid]?.latest_iteration ?? 0}`)
      .join('|');
  }, [leagueCompare, activeRunIds]);

  useEffect(() => {
    if (!selectedOppId || activeRunIds.length === 0) {
      setOppHistory(null);
      return;
    }
    let cancelled = false;
    setLoadingHist(true);
    api
      .compareLeagueHistory(activeRunIds, selectedOppId)
      .then((res) => {
        if (!cancelled) setOppHistory(res);
      })
      .catch(() => {
        if (!cancelled) setOppHistory(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingHist(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runIdsKey, selectedOppId, latestIterStamp]);

  const detailLeague: LeagueResponse | null =
    (leagueCompare && detailRunId ? leagueCompare.runs[detailRunId] : null) ??
    (leagueCompare && activeRunIds[0] ? leagueCompare.runs[activeRunIds[0]] : null);

  const opponents = leagueCompare?.opponents ?? [];

  const allKinds = useMemo(() => {
    const s = new Set<string>();
    for (const o of opponents) s.add(o.kind);
    return ['all', ...Array.from(s).sort()];
  }, [opponents]);

  // Filtered + sorted cross-run opponents matrix
  const filteredMatrix = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = opponents.filter((o) => {
      if (sharedOnly && o.shared_count < 2) return false;
      if (kindFilter !== 'all' && o.kind !== kindFilter) return false;
      if (q && !o.entry_id.toLowerCase().includes(q) && !o.kind.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });

    list.sort((a: LeagueCompareOpponent, b: LeagueCompareOpponent) => {
      if (matrixSortKey === 'shared') {
        const sc = b.shared_count - a.shared_count;
        if (sc !== 0) return matrixSortAsc ? -sc : sc;
        const am = a.mean_winrate ?? 2;
        const bm = b.mean_winrate ?? 2;
        if (am !== bm) return am - bm;
        return b.total_games - a.total_games;
      }
      if (matrixSortKey === 'entry_id') {
        const c = a.entry_id.localeCompare(b.entry_id);
        return matrixSortAsc ? c : -c;
      }
      if (matrixSortKey === 'kind') {
        const c = a.kind.localeCompare(b.kind);
        return matrixSortAsc ? c : -c;
      }
      if (matrixSortKey === 'mean_winrate') {
        const av = a.mean_winrate;
        const bv = b.mean_winrate;
        if (av == null && bv == null) return a.entry_id.localeCompare(b.entry_id);
        if (av == null) return 1;
        if (bv == null) return -1;
        const c = av - bv;
        return matrixSortAsc ? c : -c;
      }
      if (matrixSortKey.startsWith('run:')) {
        const rid = matrixSortKey.slice(4);
        const av = a.by_run[rid]?.ema_winrate ?? null;
        const bv = b.by_run[rid]?.ema_winrate ?? null;
        if (av == null && bv == null) return a.entry_id.localeCompare(b.entry_id);
        if (av == null) return 1;
        if (bv == null) return -1;
        const c = av - bv;
        return matrixSortAsc ? c : -c;
      }
      return 0;
    });
    return list;
  }, [opponents, sharedOnly, kindFilter, search, matrixSortKey, matrixSortAsc]);

  // Filtered + sorted single-run PFSP pool
  const detailEntries = detailLeague?.entries ?? [];
  const filteredPool = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = detailEntries.filter((e) => {
      if (kindFilter !== 'all' && e.kind !== kindFilter) return false;
      if (q && !e.entry_id.toLowerCase().includes(q) && !e.kind.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
    list.sort((a: LeagueEntry, b: LeagueEntry) => {
      const av = a[poolSortKey];
      const bv = b[poolSortKey];
      if (av == null && bv == null) return a.entry_id.localeCompare(b.entry_id);
      if (av == null) return 1;
      if (bv == null) return -1;
      let cmp = 0;
      if (typeof av === 'string' && typeof bv === 'string') cmp = av.localeCompare(bv);
      else cmp = Number(av) - Number(bv);
      return poolSortAsc ? cmp : -cmp;
    });
    return list;
  }, [detailEntries, kindFilter, search, poolSortKey, poolSortAsc]);

  const handleMatrixSort = (key: MatrixSortKey) => {
    if (matrixSortKey === key) setMatrixSortAsc((p) => !p);
    else {
      setMatrixSortKey(key);
      setMatrixSortAsc(
        key === 'entry_id' || key === 'kind' || key === 'mean_winrate' || key.startsWith('run:')
      );
    }
  };

  const matrixSortMark = (key: MatrixSortKey) =>
    matrixSortKey === key ? (matrixSortAsc ? ' ↑' : ' ↓') : '';

  const handlePoolSort = (key: PoolSortKey) => {
    if (poolSortKey === key) setPoolSortAsc((p) => !p);
    else {
      setPoolSortKey(key);
      setPoolSortAsc(key === 'entry_id' || key === 'kind' || key === 'ema_winrate');
    }
  };

  const poolSortMark = (key: PoolSortKey) =>
    poolSortKey === key ? (poolSortAsc ? ' ↑' : ' ↓') : '';

  // Build overlaid or single-run history chart series
  const historySeries: MultiSeriesSpec[] = useMemo(() => {
    if (!oppHistory || !selectedOppId) return [];
    if (isMulti) {
      const out: MultiSeriesSpec[] = [];
      activeRunIds.forEach((rid, idx) => {
        const pts = oppHistory.series[rid] ?? [];
        if (pts.length === 0) return;
        const label = leagueCompare?.runs[rid]?.display_name ?? rid;
        out.push({
          id: `opp-wr-${rid}`,
          label,
          color: RUN_PALETTE[idx % RUN_PALETTE.length],
          axis: 'left',
          format: (v: number) => `${v.toFixed(1)}%`,
          points: pts.map((p) => ({
            x: histXMode === 'wall' ? p.wall_s : p.run_timesteps,
            y: p.ema_winrate != null ? p.ema_winrate * 100 : null,
            iter: p.iteration,
          })),
        });
      });
      return out;
    }

    const rid = activeRunIds[0];
    const pts = (rid ? oppHistory.series[rid] : []) ?? [];
    return [
      {
        id: 'opp-wr',
        label: 'EMA Winrate',
        color: '#F59E2D',
        axis: 'left',
        format: (v) => `${v.toFixed(1)}%`,
        points: pts.map((p) => ({
          x: histXMode === 'wall' ? p.wall_s : p.run_timesteps,
          y: p.ema_winrate != null ? p.ema_winrate * 100 : null,
          iter: p.iteration,
        })),
      },
      {
        id: 'opp-pfsp',
        label: 'PFSP Weight',
        color: '#D8DCE3',
        axis: 'right',
        format: (v) => `${v.toFixed(1)}%`,
        points: pts.map((p) => ({
          x: histXMode === 'wall' ? p.wall_s : p.run_timesteps,
          y: p.pfsp_weight * 100,
          iter: p.iteration,
        })),
      },
    ];
  }, [oppHistory, selectedOppId, isMulti, activeRunIds, leagueCompare, histXMode]);

  if (!leagueCompare && loading) {
    return <div className="empty-state">Loading Policy Zoo…</div>;
  }

  if (!leagueCompare || activeRunIds.length === 0) {
    return <div className="empty-state">Select a run to inspect its Policy Zoo.</div>;
  }

  const sharedOppCount = opponents.filter((o) => o.shared_count >= 2).length;

  const renderHistoryPanel = () => {
    if (!selectedOppId) return null;
    const matchedEntry = detailEntries.find((e) => e.entry_id === selectedOppId);
    const oppLabel = isMulti
      ? shortOpponentName(selectedOppId)
      : shortOpponentName(selectedOppId, {
          kind: matchedEntry?.kind,
          currentRunId: detailLeague?.run_id,
          currentDisplayName: detailLeague?.display_name,
        });
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <div className="section-toolbar">
          <span className="section-label">
            Winrate Evolution · {oppLabel}
          </span>
          <div className="toolbar-group">
            <div className="segmented">
              <button
                type="button"
                className={`seg-btn ${histXMode === 'steps' ? 'active' : ''}`}
                onClick={() => {
                  setHistXMode('steps');
                  setHistZoom(null);
                }}
              >
                Steps
              </button>
              <button
                type="button"
                className={`seg-btn ${histXMode === 'wall' ? 'active' : ''}`}
                onClick={() => {
                  setHistXMode('wall');
                  setHistZoom(null);
                }}
              >
                Wall Time
              </button>
            </div>
            <button
              type="button"
              className="btn-control"
              onClick={() => setSelectedOppId(null)}
            >
              Close Curve
            </button>
          </div>
        </div>
        {loadingHist && !oppHistory ? (
          <div className="empty-state">Loading opponent history…</div>
        ) : (
          <TelemetryChart
            title={
              isMulti
                ? `Selected Runs vs ${oppLabel} (EMA Winrate)`
                : `Agudo vs ${oppLabel}`
            }
            xMode={histXMode}
            emaAlpha={0}
            zoomXRange={histZoom}
            onZoomXChange={setHistZoom}
            leftDomain={[0, 100]}
            referenceLineLeft={{ value: 50, label: '50%' }}
            series={historySeries}
          />
        )}
      </div>
    );
  };

  return (
    <>
      {/* Multi-run selected strip */}
      {isMulti && !hideRunPills && (
        <div className="section-toolbar">
          <div className="run-pills-bar">
            {activeRunIds.map((rid, idx) => {
              const r = leagueCompare.runs[rid];
              return (
                <span key={rid} className="run-pill">
                  <span
                    className="run-pill-swatch"
                    style={{ backgroundColor: RUN_PALETTE[idx % RUN_PALETTE.length] }}
                  />
                  <span className="mono">{r?.display_name ?? rid}</span>
                  <span className="dim-text mono">{r?.summary.zoo_size ?? 0} opp</span>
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

      {/* Multi-Run Shared Opponents Comparison Board */}
      {isMulti && (
        <>
          <div className="section-toolbar">
            <div className="toolbar-group">
              <div className="section-label">
                Zoo Opponents · {activeRunIds.length} Runs
              </div>
              <span className="dim-text mono">
                {sharedOppCount} shared · {opponents.length} total
              </span>
            </div>

            <div className="toolbar-group">
              {sharedOppCount > 0 && (
                <div className="segmented">
                  <button
                    type="button"
                    className={`seg-btn ${!sharedOnly ? 'active' : ''}`}
                    onClick={() => setSharedOnly(false)}
                  >
                    All ({opponents.length})
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${sharedOnly ? 'active' : ''}`}
                    onClick={() => setSharedOnly(true)}
                  >
                    Shared ({sharedOppCount})
                  </button>
                </div>
              )}
              <div className="segmented">
                {allKinds.map((k) => (
                  <button
                    key={k}
                    type="button"
                    className={`seg-btn ${kindFilter === k ? 'active' : ''}`}
                    onClick={() => setKindFilter(k)}
                  >
                    {k === 'all' ? 'All' : k}
                  </button>
                ))}
              </div>
              <input
                type="text"
                className="search-input"
                placeholder="Filter opponents..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
          </div>

          {renderHistoryPanel()}

          <div className="table-card">
            {filteredMatrix.length === 0 ? (
              <div className="empty-state" style={{ border: 'none' }}>
                {opponents.length === 0
                  ? 'No Policy Zoo snapshots ingested for any of the selected runs yet.'
                  : 'No opponents match the selected filter.'}
              </div>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th
                        className="sortable"
                        onClick={() => handleMatrixSort('entry_id')}
                      >
                        Opponent{matrixSortMark('entry_id')}
                      </th>
                      <th
                        className="sortable"
                        onClick={() => handleMatrixSort('kind')}
                      >
                        Kind{matrixSortMark('kind')}
                      </th>
                      <th
                        className="num sortable"
                        onClick={() => handleMatrixSort('shared')}
                      >
                        Runs{matrixSortMark('shared')}
                      </th>
                      <th
                        className="num sortable"
                        onClick={() => handleMatrixSort('mean_winrate')}
                      >
                        Mean WR{matrixSortMark('mean_winrate')}
                      </th>
                      {activeRunIds.map((rid, idx) => {
                        const r = leagueCompare.runs[rid];
                        const sortKey: MatrixSortKey = `run:${rid}`;
                        return (
                          <th
                            key={rid}
                            className="num sortable"
                            onClick={() => handleMatrixSort(sortKey)}
                            title={`Sort by ${r?.display_name ?? rid} winrate`}
                          >
                            <span
                              style={{
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: '6px',
                                justifyContent: 'flex-end',
                              }}
                            >
                              <span
                                className="run-pill-swatch"
                                style={{
                                  backgroundColor: RUN_PALETTE[idx % RUN_PALETTE.length],
                                }}
                              />
                              <span>{r?.display_name ?? rid}</span>
                              <span>{matrixSortMark(sortKey)}</span>
                            </span>
                          </th>
                        );
                      })}
                    </tr>
                  </thead>
                  <tbody>
                    {filteredMatrix.map((opp) => {
                      const isSel = selectedOppId === opp.entry_id;
                      const testedWrs = activeRunIds
                        .map((rid) => opp.by_run[rid]?.ema_winrate)
                        .filter((v): v is number => v != null);
                      const bestWr = testedWrs.length >= 2 ? Math.max(...testedWrs) : null;

                      return (
                        <tr
                          key={opp.entry_id}
                          className={`clickable ${isSel ? 'row-selected' : ''}`}
                          onClick={() =>
                            setSelectedOppId((prev) =>
                              prev === opp.entry_id ? null : opp.entry_id
                            )
                          }
                          title={`Click to compare winrate evolution vs ${opp.entry_id}`}
                        >
                          <td className="mono">{shortOpponentName(opp.entry_id)}</td>
                          <td>
                            <span
                              className={`tag-plain ${opp.kind === 'external' || opp.kind === 'exploiter' ? 'accent' : ''}`}
                            >
                              {opp.kind}
                            </span>
                          </td>
                          <td className="num dim-text">
                            {opp.shared_count}/{activeRunIds.length}
                          </td>
                          <td className="num">
                            {opp.mean_winrate != null ? (
                              formatPct(opp.mean_winrate, 1, true)
                            ) : (
                              <span className="dim-text">—</span>
                            )}
                          </td>
                          {activeRunIds.map((rid, idx) => {
                            const cell = opp.by_run[rid];
                            if (!cell) {
                              return (
                                <td key={rid} className="num">
                                  <span className="dim-text">—</span>
                                </td>
                              );
                            }
                            const isUntested =
                              cell.status === 'untested' || cell.ema_winrate == null;
                            if (isUntested) {
                              return (
                                <td key={rid} className="num">
                                  <span className="dim-text">— untested</span>
                                </td>
                              );
                            }
                            const wrPct = Math.max(0, Math.min(100, cell.ema_winrate! * 100));
                            const isBest =
                              bestWr != null && Math.abs(cell.ema_winrate! - bestWr) < 1e-6;
                            const color = RUN_PALETTE[idx % RUN_PALETTE.length];

                            return (
                              <td
                                key={rid}
                                className="num"
                                title={`Games: ${cell.games} (${cell.wins}W–${cell.losses}L–${cell.draws}D) · PFSP: ${(cell.pfsp_weight * 100).toFixed(1)}% · Goal diff: ${cell.goal_diff >= 0 ? '+' : ''}${cell.goal_diff}`}
                              >
                                <div className="gauge-cell">
                                  <span
                                    style={{
                                      fontWeight: isBest ? 600 : 400,
                                      color: isBest ? '#F4F6FA' : undefined,
                                    }}
                                  >
                                    {formatPct(cell.ema_winrate, 1, true)}
                                  </span>
                                  <span className="gauge-track">
                                    <span
                                      className="gauge-fill"
                                      style={{
                                        width: `${wrPct}%`,
                                        backgroundColor: color,
                                      }}
                                    />
                                  </span>
                                  <span className="dim-text" style={{ fontSize: '11px' }}>
                                    {formatInteger(cell.games)}g
                                  </span>
                                </div>
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}

      {/* Per-Run PFSP Breakdown (always shown; in multi-run mode has inline run pill switcher) */}
      <div className="section-toolbar">
        <div className="toolbar-group">
          <div className="section-label">
            {isMulti
              ? `PFSP Pool Breakdown · ${detailLeague?.display_name ?? detailRunId}`
              : `Policy Zoo · ${detailLeague?.display_name ?? detailRunId}`}
          </div>
          {detailLeague && detailLeague.snapshot_count > 0 && (
            <span className="dim-text mono">
              {detailLeague.snapshot_count} snapshots (iter {detailLeague.latest_iteration ?? 0})
            </span>
          )}
        </div>

        <div className="toolbar-group">
          {isMulti ? (
            <div className="segmented">
              {activeRunIds.map((rid, idx) => {
                const r = leagueCompare.runs[rid];
                const isActive = rid === detailRunId;
                return (
                  <button
                    key={rid}
                    type="button"
                    className={`seg-btn ${isActive ? 'active' : ''}`}
                    onClick={() => setDetailRunId(rid)}
                  >
                    <span
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '6px',
                      }}
                    >
                      <span
                        className="run-pill-swatch"
                        style={{ backgroundColor: RUN_PALETTE[idx % RUN_PALETTE.length] }}
                      />
                      <span>{r?.display_name ?? rid}</span>
                    </span>
                  </button>
                );
              })}
            </div>
          ) : (
            <>
              <div className="segmented">
                {allKinds.map((k) => (
                  <button
                    key={k}
                    type="button"
                    className={`seg-btn ${kindFilter === k ? 'active' : ''}`}
                    onClick={() => setKindFilter(k)}
                  >
                    {k === 'all' ? 'All' : k}
                  </button>
                ))}
              </div>
              <input
                type="text"
                className="search-input"
                placeholder="Filter opponents..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </>
          )}
        </div>
      </div>

      {detailLeague && (
        <>
          <div className="bm-stats-4">
            <div className="kpi-card">
              <div className="kpi-label">Pool Size</div>
              <div className="kpi-value">{formatInteger(detailLeague.summary.zoo_size)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Mean Winrate vs Zoo</div>
              <div className="kpi-value">
                {formatPct(detailLeague.summary.mean_winrate, 1, true)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Match Decisions</div>
              <div className="kpi-value">{formatInteger(detailLeague.summary.total_games)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">PFSP Policy</div>
              <div className="kpi-value" style={{ fontSize: '18px' }}>
                {detailLeague.pfsp.mode}
              </div>
              <div className="kpi-meta">
                <span>Target {formatPct(detailLeague.pfsp.target_winrate, 0, true)}</span>
                <span>Floor {formatPct(detailLeague.pfsp.floor, 0, true)}</span>
              </div>
            </div>
          </div>

          {!isMulti && renderHistoryPanel()}

          <div className="table-card">
            {filteredPool.length === 0 ? (
              <div className="empty-state" style={{ border: 'none' }}>
                {detailEntries.length === 0
                  ? 'No Policy Zoo snapshots ingested for this run yet.'
                  : 'No opponents match the selected filter.'}
              </div>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th className="sortable" onClick={() => handlePoolSort('entry_id')}>
                        Opponent{poolSortMark('entry_id')}
                      </th>
                      <th className="sortable" onClick={() => handlePoolSort('kind')}>
                        Kind{poolSortMark('kind')}
                      </th>
                      <th className="num sortable" onClick={() => handlePoolSort('step')}>
                        Step{poolSortMark('step')}
                      </th>
                      <th className="num sortable" onClick={() => handlePoolSort('ema_winrate')}>
                        Agudo Winrate{poolSortMark('ema_winrate')}
                      </th>
                      <th className="num sortable" onClick={() => handlePoolSort('pfsp_weight')}>
                        PFSP Weight{poolSortMark('pfsp_weight')}
                      </th>
                      <th className="num sortable" onClick={() => handlePoolSort('games')}>
                        Games (W–L–D){poolSortMark('games')}
                      </th>
                      <th className="num sortable" onClick={() => handlePoolSort('goal_diff')}>
                        Goal Diff{poolSortMark('goal_diff')}
                      </th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredPool.map((entry) => {
                      const isUntested = entry.status === 'untested' || entry.ema_winrate == null;
                      const wrPct = isUntested
                        ? 0
                        : Math.max(0, Math.min(100, entry.ema_winrate! * 100));
                      const pfspPct = Math.max(0, Math.min(100, entry.pfsp_weight * 100));
                      const diffSign = entry.goal_diff > 0 ? '+' : '';
                      const diffClass =
                        entry.goal_diff > 0
                          ? 'polarity-pos'
                          : entry.goal_diff < 0
                            ? 'polarity-neg'
                            : 'muted-text';
                      const isSel = selectedOppId === entry.entry_id;

                      return (
                        <tr
                          key={entry.entry_id}
                          className={`clickable ${isSel ? 'row-selected' : ''}`}
                          onClick={() =>
                            setSelectedOppId((prev) =>
                              prev === entry.entry_id ? null : entry.entry_id
                            )
                          }
                          title={`Click to view winrate history · ${entry.entry_id}`}
                        >
                          <td className="mono">
                            {shortOpponentName(entry.entry_id, {
                              kind: entry.kind,
                              currentRunId: detailLeague?.run_id,
                              currentDisplayName: detailLeague?.display_name,
                            })}
                          </td>
                          <td>
                            <span
                              className={`tag-plain ${entry.kind === 'external' || entry.kind === 'exploiter' ? 'accent' : ''}`}
                            >
                              {entry.kind}
                            </span>
                          </td>
                          <td className="num">{entry.step > 0 ? formatSteps(entry.step) : '—'}</td>
                          <td className="num">
                            {isUntested ? (
                              <span className="dim-text">—</span>
                            ) : (
                              <div className="gauge-cell">
                                <span>{formatPct(entry.ema_winrate, 1, true)}</span>
                                <span className="gauge-track">
                                  <span className="gauge-fill" style={{ width: `${wrPct}%` }} />
                                </span>
                              </div>
                            )}
                          </td>
                          <td className="num">
                            <div className="gauge-cell">
                              <span>{pfspPct.toFixed(1)}%</span>
                              <span className="gauge-track">
                                <span
                                  className="gauge-fill silver"
                                  style={{ width: `${Math.min(100, pfspPct * 4)}%` }}
                                />
                              </span>
                            </div>
                          </td>
                          <td className="num">
                            {formatInteger(entry.games)}{' '}
                            <span className="dim-text">
                              ({entry.wins}–{entry.losses}–{entry.draws})
                            </span>
                          </td>
                          <td className={`num ${diffClass}`}>
                            {diffSign}
                            {formatInteger(entry.goal_diff)}{' '}
                            <span className="dim-text">
                              ({entry.goals_for}–{entry.goals_against})
                            </span>
                          </td>
                          <td>
                            <span className="muted-text">{entry.status}</span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </>
  );
};
