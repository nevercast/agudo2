import React, { useMemo, useState } from 'react';
import { RUN_PALETTE, formatInteger, formatPct, formatSteps } from '../format';
import type { BenchmarksResponse, LeaderboardEntry } from '../types';
import { KoOpenLegend, KoOpenSplitBar } from './KoOpenSplitBar';
import { TelemetryChart, type MultiSeriesSpec } from './TelemetryChart';

interface BenchmarksViewProps {
  benchmarks: BenchmarksResponse | null;
  mode: string;
  onModeChange: (m: string) => void;
  suiteId: string;
  onSuiteChange: (s: string) => void;
  scope: 'selected' | 'all';
  onScopeChange: (s: 'selected' | 'all') => void;
  selectedRunIds: string[];
  loading: boolean;
  section?: 'all' | 'gauntlet' | 'mechanics';
  hideControls?: boolean;
}

type AnchorSortKey = 'elo' | 'winrate' | 'name';

export const BenchmarksView: React.FC<BenchmarksViewProps> = ({
  benchmarks,
  mode,
  onModeChange,
  suiteId,
  onSuiteChange,
  scope,
  onScopeChange,
  selectedRunIds,
  loading,
  section = 'all',
  hideControls = false,
}) => {
  const [focusedPolicyHash, setFocusedPolicyHash] = useState<string>('');
  const [anchorSortKey, setAnchorSortKey] = useState<AnchorSortKey>('elo');
  const [anchorSortAsc, setAnchorSortAsc] = useState<boolean>(false);
  const [diagView, setDiagView] = useState<'table' | 'charts'>('charts');
  const [diagMode, setDiagMode] = useState<'summary' | 'probes'>('summary');
  const [detFilter, setDetFilter] = useState<'all' | 'det' | 'stoch'>('all');
  const [diagZoom, setDiagZoom] = useState<[number, number] | null>(null);

  const leaderboard = benchmarks?.leaderboard ?? [];
  const anchors = benchmarks?.anchors ?? [];
  const h2h = benchmarks?.h2h ?? [];

  const nonAnchorModels = useMemo(
    () => leaderboard.filter((e) => !e.is_anchor),
    [leaderboard]
  );

  const focusedModel: LeaderboardEntry | undefined = useMemo(() => {
    if (focusedPolicyHash) {
      const found = nonAnchorModels.find((m) => m.policy_hash === focusedPolicyHash);
      if (found) return found;
    }
    return nonAnchorModels[0];
  }, [nonAnchorModels, focusedPolicyHash]);

  // Top 2 compared models when user selected >= 2 runs and both appear in leaderboard
  const comparedModels = useMemo(() => {
    if (selectedRunIds.length < 2) return [];
    const byRun: LeaderboardEntry[] = [];
    for (const rid of selectedRunIds) {
      const best = nonAnchorModels.find((m) => m.run_id === rid);
      if (best) byRun.push(best);
    }
    return byRun;
  }, [selectedRunIds, nonAnchorModels]);

  const sortedAnchorMatrix = useMemo(() => {
    if (!focusedModel) return [];
    const rows = anchors.map((a) => {
      const cell = focusedModel.anchor_winrates[a.policy_hash];
      return {
        policy_hash: a.policy_hash,
        name: a.name,
        elo: a.elo,
        winrate: cell?.winrate ?? null,
        games: cell?.games ?? 0,
        goals_for: cell?.goals_for ?? null,
        goals_against: cell?.goals_against ?? null,
        ko_for: cell?.ko_for ?? null,
        open_for: cell?.open_for ?? null,
        ko_against: cell?.ko_against ?? null,
        open_against: cell?.open_against ?? null,
      };
    });
    rows.sort((a, b) => {
      if (anchorSortKey === 'name') {
        const cmp = a.name.localeCompare(b.name);
        return anchorSortAsc ? cmp : -cmp;
      }
      const av = a[anchorSortKey];
      const bv = b[anchorSortKey];
      if (av == null && bv == null) return a.name.localeCompare(b.name);
      if (av == null) return 1;
      if (bv == null) return -1;
      if (av !== bv) return anchorSortAsc ? av - bv : bv - av;
      return (b.elo ?? -1e9) - (a.elo ?? -1e9);
    });
    return rows;
  }, [focusedModel, anchors, anchorSortKey, anchorSortAsc]);

  const anchorMatrixMaxGpg = useMemo(() => {
    let maxGpg = 0;
    for (const r of sortedAnchorMatrix) {
      const g = r.games > 0 ? r.games : 1;
      if (r.goals_for != null && (r.ko_for != null || r.open_for != null)) {
        maxGpg = Math.max(maxGpg, r.goals_for / g);
      }
      if (r.goals_against != null && (r.ko_against != null || r.open_against != null)) {
        maxGpg = Math.max(maxGpg, r.goals_against / g);
      }
    }
    return maxGpg;
  }, [sortedAnchorMatrix]);

  const handleAnchorSort = (key: AnchorSortKey) => {
    if (anchorSortKey === key) setAnchorSortAsc((p) => !p);
    else {
      setAnchorSortKey(key);
      setAnchorSortAsc(key === 'name');
    }
  };

  const sortInd = (key: AnchorSortKey) => (anchorSortKey === key ? (anchorSortAsc ? ' ↑' : ' ↓') : '');

  const filteredDiagSummaries = useMemo(() => {
    const rows = benchmarks?.diag_summaries ?? [];
    if (detFilter === 'all') return rows;
    return rows.filter((r) => (detFilter === 'det' ? r.deterministic === true : r.deterministic === false));
  }, [benchmarks, detFilter]);

  const filteredDiagProbes = useMemo(() => {
    const rows = benchmarks?.diag_probes ?? [];
    if (detFilter === 'all') return rows;
    return rows.filter((r) => (detFilter === 'det' ? r.deterministic === true : r.deterministic === false));
  }, [benchmarks, detFilter]);

  const diagSummaryAsc = useMemo(
    () =>
      [...filteredDiagSummaries].sort(
        (a, b) => a.step - b.step || a.checkpoint_name.localeCompare(b.checkpoint_name)
      ),
    [filteredDiagSummaries]
  );

  const diagProbesByOpp = useMemo(() => {
    const grouped = new Map<string, typeof filteredDiagProbes>();
    for (const p of filteredDiagProbes) {
      const list = grouped.get(p.opponent) ?? [];
      list.push(p);
      grouped.set(p.opponent, list);
    }
    for (const list of grouped.values()) {
      list.sort((a, b) => a.step - b.step || a.checkpoint_name.localeCompare(b.checkpoint_name));
    }
    return Array.from(grouped.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [filteredDiagProbes]);

  const buildProbeOppSeries = (
    pickVal: (p: (typeof filteredDiagProbes)[number]) => number | null,
    fmt: (v: number) => string
  ): MultiSeriesSpec[] =>
    diagProbesByOpp.map(([opp, pts], idx) => ({
      id: `opp-${opp}`,
      label: opp.replace(/^(external_|cheese_)/, ''),
      color: RUN_PALETTE[idx % RUN_PALETTE.length],
      axis: 'left',
      format: fmt,
      points: pts.map((p) => ({
        x: p.step,
        y: pickVal(p),
        label: p.checkpoint_name,
      })),
    }));

  if (!benchmarks && loading) {
    return <div className="empty-state">Loading benchmarks…</div>;
  }

  const showGauntlet = section === 'all' || section === 'gauntlet';
  const showMechanics = section === 'all' || section === 'mechanics';
  const rippleAnchor = anchors.find((a) => a.name.toLowerCase().includes('ripple'));

  return (
    <>
      {/* Mode / Scope / Suite Controls */}
      {!hideControls && (
      <div className="section-toolbar">
        <div className="toolbar-group">
          <div className="segmented" role="group" aria-label="Game Mode">
            {(benchmarks?.modes ?? ['1v1']).map((m) => (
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
        </div>

        {(benchmarks?.suites ?? []).length > 0 && (
          <select
            className="select-control"
            value={suiteId}
            onChange={(e) => onSuiteChange(e.target.value)}
            aria-label="Filter by Gauntlet suite"
          >
            <option value="">All Suites (Unified Regularized B-T)</option>
            {(benchmarks?.suites ?? []).map((s) => (
              <option key={s} value={s}>
                Suite: {s}
              </option>
            ))}
          </select>
        )}
      </div>
      )}

      {showGauntlet && (
      <>
      {/* Side-by-Side Model Comparison Strip when >= 2 selected runs have evaluations */}
      {comparedModels.length >= 2 && (
        <>
          <div className="table-card desktop-only-table">
            <div className="table-card-head">
              <span className="section-label">Selected Model Comparison ({mode})</span>
              <span className="dim-text">Best evaluated checkpoint per selected run</span>
            </div>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th className="num">B-T Elo (±95% CI)</th>
                    <th className="num">Mean Anchor WR</th>
                    {anchors.map((a) => (
                      <th key={a.policy_hash} className="num">
                        {a.name.replace(/^external_/, '')}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {comparedModels.map((m) => {
                    const ciHalf =
                      m.lower_95 != null && m.upper_95 != null ? (m.upper_95 - m.lower_95) / 2 : null;
                    return (
                      <tr key={m.policy_hash}>
                        <td className="mono">{m.name}</td>
                        <td className="num">
                          {m.elo != null ? Math.round(m.elo).toLocaleString() : '—'}
                          {ciHalf != null && (
                            <span className="dim-text"> ± {Math.round(ciHalf)}</span>
                          )}
                        </td>
                        <td className="num">{formatPct(m.mean_anchor_winrate, 1, true)}</td>
                        {anchors.map((a) => {
                          const cell = m.anchor_winrates[a.policy_hash];
                          return (
                            <td key={a.policy_hash} className="num">
                              {cell?.winrate != null ? formatPct(cell.winrate, 1, true) : '—'}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="mobile-delta-cards">
            <div className="delta-card">
              <div className="delta-card-title">Selected Model Elo &amp; Anchors ({mode})</div>
              {comparedModels.map((m, idx) => {
                const base = comparedModels[0];
                const dElo =
                  idx > 0 && m.elo != null && base.elo != null ? Math.round(m.elo - base.elo) : null;
                const ripCell = rippleAnchor ? m.anchor_winrates[rippleAnchor.policy_hash] : undefined;
                return (
                  <div key={m.policy_hash} className="delta-row">
                    <div className="delta-run-label">
                      <span
                        className="run-pill-swatch"
                        style={{ backgroundColor: RUN_PALETTE[idx % RUN_PALETTE.length] }}
                      />
                      <span className="mono delta-run-name">{m.name}</span>
                    </div>
                    <div className="delta-val-group tabular">
                      <span className="mono" style={{ fontWeight: 600 }}>
                        {m.elo != null ? Math.round(m.elo).toLocaleString() : '—'}
                      </span>
                      {dElo !== null && (
                        <span className={dElo > 0 ? 'polarity-pos' : dElo < 0 ? 'polarity-neg' : 'dim-text'}>
                          {dElo > 0 ? `+${dElo}` : `${dElo}`}
                        </span>
                      )}
                      <span className="dim-text">
                        WR {formatPct(m.mean_anchor_winrate, 0, true)}
                        {ripCell?.winrate != null ? ` · Rip ${formatPct(ripCell.winrate, 0, true)}` : ''}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}

      {/* 1. Unified Checkpoint Leaderboard */}
      <div className="section-toolbar">
        <div className="section-label">
          Checkpoint Leaderboard ({mode} · Regularized B-T Elo)
        </div>
        <span className="dim-text">
          Anchor ref: <span className="mono">{benchmarks?.elo_anchor ?? 'external_nexto'}</span> ={' '}
          {Math.round(benchmarks?.elo_anchor_rating ?? 1102).toLocaleString()}
        </span>
      </div>

      <div className="table-card">
        {leaderboard.length === 0 ? (
          <div className="empty-state" style={{ border: 'none' }}>
            No evaluations ingested for {mode} yet.
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model / Anchor</th>
                  <th>Kind</th>
                  <th className="num">Step</th>
                  <th className="num">Elo ± 95% CI</th>
                  <th className="num">Games</th>
                  {anchors.slice(0, 6).map((a) => (
                    <th key={a.policy_hash} className="num">
                      {a.name.replace(/^(external_|cheese_)/, '')}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {leaderboard.map((row) => {
                  const ciHalf =
                    row.lower_95 != null && row.upper_95 != null
                      ? (row.upper_95 - row.lower_95) / 2
                      : null;
                  const isFocused = !row.is_anchor && focusedModel?.policy_hash === row.policy_hash;
                  return (
                    <tr
                      key={row.policy_hash}
                      className={`${!row.is_anchor ? 'clickable' : ''} ${isFocused ? 'row-selected' : ''}`}
                      onClick={() => {
                        if (!row.is_anchor) setFocusedPolicyHash(row.policy_hash);
                      }}
                    >
                      <td className="mono">{row.name}</td>
                      <td>
                        <span className={`tag-plain ${row.is_anchor ? '' : 'accent'}`}>
                          {row.is_anchor ? 'anchor' : row.kind}
                        </span>
                      </td>
                      <td className="num">{row.step > 0 ? formatSteps(row.step) : '—'}</td>
                      <td className="num">
                        {row.elo != null ? Math.round(row.elo).toLocaleString() : '—'}
                        {ciHalf != null && ciHalf > 0 && (
                          <span className="dim-text"> ± {Math.round(ciHalf)}</span>
                        )}
                      </td>
                      <td className="num muted-text">{formatInteger(row.games)}</td>
                      {anchors.slice(0, 6).map((a) => {
                        if (row.policy_hash === a.policy_hash) {
                          return (
                            <td key={a.policy_hash} className="num dim-text">
                              —
                            </td>
                          );
                        }
                        const cell = row.anchor_winrates[a.policy_hash];
                        return (
                          <td key={a.policy_hash} className="num">
                            {cell?.winrate != null ? formatPct(cell.winrate, 1, true) : '—'}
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

      {/* 2. Focused Model Anchor Matrix (with KO vs Open-Play splits) */}
      {focusedModel && sortedAnchorMatrix.length > 0 && (
        <>
          <div className="section-toolbar">
            <div className="section-label">Anchor Matrix · {focusedModel.name}</div>
            <div className="toolbar-group">
              <KoOpenLegend />
              {nonAnchorModels.length > 1 && (
                <select
                  className="select-control"
                  value={focusedModel.policy_hash}
                  onChange={(e) => setFocusedPolicyHash(e.target.value)}
                  aria-label="Inspect model anchor matrix"
                >
                  {nonAnchorModels.map((m) => (
                    <option key={m.policy_hash} value={m.policy_hash}>
                      {m.name} {m.elo != null ? `(Elo ${Math.round(m.elo)})` : ''}
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>

          <div className="table-card">
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th className="sortable" onClick={() => handleAnchorSort('name')}>
                      Anchor Opponent{sortInd('name')}
                    </th>
                    <th className="num sortable" onClick={() => handleAnchorSort('elo')}>
                      Anchor Elo{sortInd('elo')}
                    </th>
                    <th className="num sortable" onClick={() => handleAnchorSort('winrate')}>
                      Agudo Winrate{sortInd('winrate')}
                    </th>
                    <th className="center">Goals For</th>
                    <th className="center">Goals Against</th>
                  </tr>
                </thead>
                <tbody>
                  {sortedAnchorMatrix.map((r) => {
                    const wrPct = r.winrate != null ? Math.max(0, Math.min(100, r.winrate * 100)) : 0;
                    return (
                      <tr key={r.policy_hash}>
                        <td className="mono">{r.name}</td>
                        <td className="num">{r.elo != null ? Math.round(r.elo).toLocaleString() : '—'}</td>
                        <td className="num">
                          {r.winrate == null ? (
                            <span className="dim-text">—</span>
                          ) : (
                            <div className="gauge-cell">
                              <span>{formatPct(r.winrate, 1, true)}</span>
                              <span className="gauge-track">
                                <span className="gauge-fill" style={{ width: `${wrPct}%` }} />
                              </span>
                            </div>
                          )}
                        </td>
                        <td className="center">
                          <KoOpenSplitBar
                            total={r.goals_for}
                            ko={r.ko_for}
                            open={r.open_for}
                            games={r.games}
                            maxGoalsPerGame={anchorMatrixMaxGpg}
                            label="For"
                          />
                        </td>
                        <td className="center">
                          <KoOpenSplitBar
                            total={r.goals_against}
                            ko={r.ko_against}
                            open={r.open_against}
                            games={r.games}
                            maxGoalsPerGame={anchorMatrixMaxGpg}
                            label="Against"
                          />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {/* 3. Direct Head-to-Head Comparisons */}
      <div className="section-toolbar">
        <div className="section-label">Direct Head-to-Head Comparisons</div>
        <div className="toolbar-group">
          <KoOpenLegend />
          <span className="dim-text">{h2h.length} matchups</span>
        </div>
      </div>

      <div className="table-card">
        {h2h.length === 0 ? (
          <div className="empty-state" style={{ border: 'none' }}>
            No direct H2H matches recorded for this filter.
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Matchup (A vs B)</th>
                  <th className="num">Games</th>
                  <th className="num">A Winrate ± 95% CI</th>
                  <th className="num">Δ Elo</th>
                  <th className="center">A Goals</th>
                  <th className="center">B Goals</th>
                </tr>
              </thead>
              <tbody>
                {h2h.map((m) => {
                  const ciHalf = ((m.ci95[1] - m.ci95[0]) / 2) * 100;
                  const eloSign = m.elo_diff_a_minus_b > 0 ? '+' : '';
                  const eloClass =
                    m.elo_diff_a_minus_b > 0
                      ? 'polarity-pos'
                      : m.elo_diff_a_minus_b < 0
                        ? 'polarity-neg'
                        : 'muted-text';
                  const safeGames = m.games > 0 ? m.games : 1;
                  const rowMaxGpg = Math.max(m.a_goals / safeGames, m.b_goals / safeGames);
                  return (
                    <tr key={m.id}>
                      <td>
                        <span className="mono">{m.a}</span>{' '}
                        <span className="dim-text">vs</span>{' '}
                        <span className="mono muted-text">{m.b}</span>
                      </td>
                      <td className="num">{m.games}</td>
                      <td className="num">
                        <div className="gauge-cell">
                          <span>
                            {formatPct(m.a_winrate, 1, true)}{' '}
                            <span className="dim-text">± {ciHalf.toFixed(1)}%</span>
                          </span>
                          <span className="gauge-track">
                            <span
                              className="gauge-fill"
                              style={{ width: `${Math.max(0, Math.min(100, m.a_winrate * 100))}%` }}
                            />
                          </span>
                        </div>
                      </td>
                      <td className={`num ${eloClass}`}>
                        {eloSign}
                        {Math.round(m.elo_diff_a_minus_b)}
                      </td>
                      <td className="center">
                        <KoOpenSplitBar
                          total={m.a_goals}
                          ko={m.a_ko_goals}
                          open={m.a_open_goals}
                          games={m.games}
                          maxGoalsPerGame={rowMaxGpg}
                          label={m.a}
                        />
                      </td>
                      <td className="center">
                        <KoOpenSplitBar
                          total={m.b_goals}
                          ko={m.b_ko_goals}
                          open={m.b_open_goals}
                          games={m.games}
                          maxGoalsPerGame={rowMaxGpg}
                          label={m.b}
                        />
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

      {/* 4. Mechanics & Speed Progression */}
      {showMechanics && (
      <>
      <div className="section-toolbar">
        <div className="section-label">Mechanics & Speed Progression</div>
        <div className="toolbar-group">
          {diagView === 'charts' && diagZoom && (
            <button type="button" className="btn-control" onClick={() => setDiagZoom(null)}>
              Reset zoom
            </button>
          )}
          <div className="segmented" role="group" aria-label="Mechanics display mode">
            <button
              type="button"
              className={`seg-btn ${diagView === 'charts' ? 'active' : ''}`}
              onClick={() => setDiagView('charts')}
            >
              Charts
            </button>
            <button
              type="button"
              className={`seg-btn ${diagView === 'table' ? 'active' : ''}`}
              onClick={() => setDiagView('table')}
            >
              Table
            </button>
          </div>
          <div className="segmented">
            <button
              type="button"
              className={`seg-btn ${diagMode === 'summary' ? 'active' : ''}`}
              onClick={() => setDiagMode('summary')}
            >
              Checkpoint Summary
            </button>
            <button
              type="button"
              className={`seg-btn ${diagMode === 'probes' ? 'active' : ''}`}
              onClick={() => setDiagMode('probes')}
            >
              Per-Opponent Probes
            </button>
          </div>
          <div className="segmented">
            <button
              type="button"
              className={`seg-btn ${detFilter === 'all' ? 'active' : ''}`}
              onClick={() => setDetFilter('all')}
            >
              All
            </button>
            <button
              type="button"
              className={`seg-btn ${detFilter === 'det' ? 'active' : ''}`}
              onClick={() => setDetFilter('det')}
            >
              Deterministic
            </button>
            <button
              type="button"
              className={`seg-btn ${detFilter === 'stoch' ? 'active' : ''}`}
              onClick={() => setDetFilter('stoch')}
            >
              Stochastic
            </button>
          </div>
        </div>
      </div>

      {diagView === 'charts' ? (
        (diagMode === 'summary' ? diagSummaryAsc : filteredDiagProbes).length === 0 ? (
          <div className="table-card">
            <div className="empty-state" style={{ border: 'none' }}>
              No mechanics diagnostic probes recorded yet.
            </div>
          </div>
        ) : diagMode === 'summary' ? (
          <div className="charts-grid">
            <TelemetryChart
              title="Speed & Supersonic"
              xMode="steps"
              emaAlpha={0}
              showPoints
              zoomXRange={diagZoom}
              onZoomXChange={setDiagZoom}
              series={[
                {
                  id: 'diag-speed',
                  label: 'Mean Speed',
                  color: '#F59E2D',
                  axis: 'left',
                  format: (v) => `${Math.round(v)}`,
                  points: diagSummaryAsc.map((d) => ({
                    x: d.step,
                    y: d.mean_speed,
                    label: d.checkpoint_name,
                  })),
                },
                {
                  id: 'diag-sup',
                  label: 'Supersonic',
                  color: '#D8DCE3',
                  axis: 'right',
                  format: (v) => `${v.toFixed(1)}%`,
                  points: diagSummaryAsc.map((d) => ({
                    x: d.step,
                    y: d.sup_pct,
                    label: d.checkpoint_name,
                  })),
                },
              ]}
            />
            <TelemetryChart
              title="Aerial Mechanics"
              xMode="steps"
              emaAlpha={0}
              showPoints
              zoomXRange={diagZoom}
              onZoomXChange={setDiagZoom}
              series={[
                {
                  id: 'diag-high-air',
                  label: 'High Air',
                  color: '#F59E2D',
                  axis: 'left',
                  format: (v) => `${v.toFixed(2)}%`,
                  points: diagSummaryAsc.map((d) => ({
                    x: d.step,
                    y: d.high_air_pct,
                    label: d.checkpoint_name,
                  })),
                },
                {
                  id: 'diag-z250',
                  label: 'Aerial z>250',
                  color: '#D8DCE3',
                  axis: 'right',
                  format: (v) => `${Math.round(v)}`,
                  points: diagSummaryAsc.map((d) => ({
                    x: d.step,
                    y: d.aerial_touches_z250,
                    label: d.checkpoint_name,
                  })),
                },
              ]}
            />
            <TelemetryChart
              title="Air & Boost Usage"
              xMode="steps"
              emaAlpha={0}
              showPoints
              zoomXRange={diagZoom}
              onZoomXChange={setDiagZoom}
              series={[
                {
                  id: 'diag-air',
                  label: 'Air',
                  color: '#F59E2D',
                  axis: 'left',
                  format: (v) => `${v.toFixed(1)}%`,
                  points: diagSummaryAsc.map((d) => ({
                    x: d.step,
                    y: d.air_pct,
                    label: d.checkpoint_name,
                  })),
                },
                {
                  id: 'diag-boost',
                  label: 'Boost',
                  color: '#D8DCE3',
                  axis: 'right',
                  format: (v) => `${v.toFixed(1)}%`,
                  points: diagSummaryAsc.map((d) => ({
                    x: d.step,
                    y: d.bst_pct,
                    label: d.checkpoint_name,
                  })),
                },
              ]}
            />
            <TelemetryChart
              title="Contact & Scoring"
              xMode="steps"
              emaAlpha={0}
              showPoints
              zoomXRange={diagZoom}
              onZoomXChange={setDiagZoom}
              series={[
                {
                  id: 'diag-touch-dv',
                  label: 'Touch ΔV',
                  color: '#F59E2D',
                  axis: 'left',
                  format: (v) => `${Math.round(v)}`,
                  points: diagSummaryAsc.map((d) => ({
                    x: d.step,
                    y: d.mean_touch_dv,
                    label: d.checkpoint_name,
                  })),
                },
                {
                  id: 'diag-gdiff',
                  label: 'Goal Diff',
                  color: '#D8DCE3',
                  axis: 'right',
                  format: (v) => `${v >= 0 ? '+' : ''}${Math.round(v)}`,
                  points: diagSummaryAsc.map((d) => ({
                    x: d.step,
                    y:
                      d.goals_for != null && d.goals_against != null
                        ? d.goals_for - d.goals_against
                        : null,
                    label: d.checkpoint_name,
                  })),
                },
              ]}
            />
          </div>
        ) : (
          <div className="charts-grid">
            <TelemetryChart
              title="Mean Speed by Opponent"
              xMode="steps"
              emaAlpha={0}
              showPoints
              zoomXRange={diagZoom}
              onZoomXChange={setDiagZoom}
              series={buildProbeOppSeries((p) => p.mean_speed, (v) => `${Math.round(v)}`)}
            />
            <TelemetryChart
              title="Aerial z>250 by Opponent"
              xMode="steps"
              emaAlpha={0}
              showPoints
              zoomXRange={diagZoom}
              onZoomXChange={setDiagZoom}
              series={buildProbeOppSeries((p) => p.aerial_touches_z250, (v) => `${Math.round(v)}`)}
            />
            <TelemetryChart
              title="High Air % by Opponent"
              xMode="steps"
              emaAlpha={0}
              showPoints
              zoomXRange={diagZoom}
              onZoomXChange={setDiagZoom}
              series={buildProbeOppSeries((p) => p.high_air_pct, (v) => `${v.toFixed(2)}%`)}
            />
            <TelemetryChart
              title="Goal Diff (F−A) by Opponent"
              xMode="steps"
              emaAlpha={0}
              showPoints
              zoomXRange={diagZoom}
              onZoomXChange={setDiagZoom}
              referenceLineLeft={{ value: 0, label: '0' }}
              series={buildProbeOppSeries(
                (p) =>
                  p.goals_for != null && p.goals_against != null
                    ? p.goals_for - p.goals_against
                    : null,
                (v) => `${v >= 0 ? '+' : ''}${Math.round(v)}`
              )}
            />
          </div>
        )
      ) : (
        <div className="table-card">
        {(diagMode === 'summary' ? filteredDiagSummaries : filteredDiagProbes).length === 0 ? (
          <div className="empty-state" style={{ border: 'none' }}>
            No mechanics diagnostic probes recorded yet.
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Checkpoint</th>
                  {diagMode === 'probes' && <th>Opponent</th>}
                  <th className="num">Step</th>
                  <th>Eval</th>
                  <th className="num">Mean Speed</th>
                  <th className="num">Supersonic</th>
                  <th className="num">Boost</th>
                  <th className="num">Air</th>
                  <th className="num">High Air</th>
                  <th className="num">Aerial z&gt;250</th>
                  <th className="num">Touch ΔV</th>
                  {diagMode === 'summary' ? (
                    <th className="num">Closest Bot</th>
                  ) : (
                    <>
                      <th className="num">Action Ex8</th>
                      <th className="num">L1 Sim</th>
                    </>
                  )}
                  <th className="num">Goals (F–A)</th>
                </tr>
              </thead>
              <tbody>
                {diagMode === 'summary'
                  ? filteredDiagSummaries.map((d, idx) => (
                      <tr key={`${d.policy_hash}-${d.deterministic}-${idx}`}>
                        <td className="mono">{d.checkpoint_name}</td>
                        <td className="num">{d.step > 0 ? formatSteps(d.step) : '—'}</td>
                        <td>
                          <span className="tag-plain">
                            {d.deterministic === true ? 'det' : d.deterministic === false ? 'stoch' : `${d.probe_count}p`}
                          </span>
                        </td>
                        <td className="num">{d.mean_speed != null ? Math.round(d.mean_speed) : '—'}</td>
                        <td className="num">{formatPct(d.sup_pct, 1, false)}</td>
                        <td className="num">{formatPct(d.bst_pct, 1, false)}</td>
                        <td className="num">{formatPct(d.air_pct, 1, false)}</td>
                        <td className="num">{formatPct(d.high_air_pct, 2, false)}</td>
                        <td className="num">{formatInteger(d.aerial_touches_z250)}</td>
                        <td className="num">{d.mean_touch_dv != null ? Math.round(d.mean_touch_dv) : '—'}</td>
                        <td
                          className="num mono"
                          title={
                            d.closest_l1_sim_pct != null
                              ? `Masked L1 similarity: ${d.closest_l1_sim_pct.toFixed(1)}%`
                              : undefined
                          }
                        >
                          {d.closest_bot ? (
                            <>
                              {d.closest_bot}{' '}
                              <span className="dim-text">
                                {formatPct(d.closest_exact8_pct ?? null, 1, false)}
                              </span>
                            </>
                          ) : (
                            '—'
                          )}
                        </td>
                        <td className="num">
                          {d.goals_for ?? '—'}–{d.goals_against ?? '—'}
                        </td>
                      </tr>
                    ))
                  : filteredDiagProbes.map((p) => (
                      <tr key={p.id}>
                        <td className="mono">{p.checkpoint_name}</td>
                        <td className="mono muted-text">{p.opponent}</td>
                        <td className="num">{p.step > 0 ? formatSteps(p.step) : '—'}</td>
                        <td>
                          <span className="tag-plain">
                            {p.deterministic === true ? 'det' : p.deterministic === false ? 'stoch' : '—'}
                          </span>
                        </td>
                        <td className="num">{p.mean_speed != null ? Math.round(p.mean_speed) : '—'}</td>
                        <td className="num">{formatPct(p.sup_pct, 1, false)}</td>
                        <td className="num">{formatPct(p.bst_pct, 1, false)}</td>
                        <td className="num">{formatPct(p.air_pct, 1, false)}</td>
                        <td className="num">{formatPct(p.high_air_pct, 2, false)}</td>
                        <td className="num">{formatInteger(p.aerial_touches_z250)}</td>
                        <td className="num">{p.mean_touch_dv != null ? Math.round(p.mean_touch_dv) : '—'}</td>
                        <td className="num">{formatPct(p.action_exact8_pct ?? null, 1, false)}</td>
                        <td className="num">{formatPct(p.action_l1_sim_pct ?? null, 1, false)}</td>
                        <td className="num">
                          {p.goals_for ?? '—'}–{p.goals_against ?? '—'}
                        </td>
                      </tr>
                    ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      )}
      </>
      )}
    </>
  );
};
