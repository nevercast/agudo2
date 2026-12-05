import React, { useMemo, useState } from 'react';
import {
  RUN_PALETTE,
  formatAge,
  formatDuration,
  formatFixed,
  formatInteger,
  formatPct,
  formatSteps,
} from '../format';
import type { AlertEvent, CompareRunsResponse, RunCompareEntry } from '../types';
import { TelemetryChart, type ChartMarker, type MultiSeriesSpec } from './TelemetryChart';

interface TrainingViewProps {
  compareData: CompareRunsResponse | null;
  selectedRunIds: string[];
  focusedAlert: AlertEvent | null;
  onClearFocusedAlert: () => void;
  onRemoveRun: (runId: string) => void;
  onOpenPicker: () => void;
  loading: boolean;
}

function renderVal(val: unknown): string {
  if (val === null || val === undefined) return '—';
  if (typeof val === 'boolean') return val ? 'true' : 'false';
  if (typeof val === 'number') return String(val);
  if (typeof val === 'string') return val;
  if (Array.isArray(val)) return val.length ? val.join(', ') : '[]';
  return JSON.stringify(val);
}

function chartMatchesMetric(chartKey: string, metricKey: string | undefined): boolean {
  if (!metricKey) return false;
  if (chartKey === 'value') return metricKey.includes('ev_sparse') || metricKey.includes('goals_per_min');
  if (chartKey === 'league') return metricKey.includes('winrate') || metricKey.includes('zoo');
  if (chartKey === 'stability') return metricKey.includes('kl') || metricKey.includes('entropy');
  if (chartKey === 'throughput') return metricKey.includes('sps');
  return false;
}

export const TrainingView: React.FC<TrainingViewProps> = ({
  compareData,
  selectedRunIds,
  focusedAlert,
  onClearFocusedAlert,
  onRemoveRun,
  onOpenPicker,
  loading,
}) => {
  const [xMode, setXMode] = useState<'steps' | 'wall'>('steps');
  const [emaAlpha, setEmaAlpha] = useState<number>(0.1);
  const [zoomXRange, setZoomXRange] = useState<[number, number] | null>(null);
  const [configOpen, setConfigOpen] = useState<boolean>(false);

  const runs: RunCompareEntry[] = useMemo(() => {
    if (!compareData) return [];
    return selectedRunIds
      .map((id) => compareData.runs[id])
      .filter((r): r is RunCompareEntry => Boolean(r));
  }, [compareData, selectedRunIds]);

  const isMulti = runs.length > 1;
  const primary = runs[0];

  const configGroups = useMemo(() => {
    if (!primary || isMulti) return [];
    const cfg = primary.config ?? {};
    const topScalar: Array<[string, unknown]> = [];
    const sections: Array<{ name: string; entries: Array<[string, unknown]> }> = [];
    for (const [k, v] of Object.entries(cfg)) {
      if (v && typeof v === 'object' && !Array.isArray(v)) {
        const flat: Array<[string, unknown]> = [];
        for (const [subK, subV] of Object.entries(v as Record<string, unknown>)) {
          if (subV && typeof subV === 'object' && !Array.isArray(subV)) {
            for (const [leafK, leafV] of Object.entries(subV as Record<string, unknown>)) {
              flat.push([`${subK}.${leafK}`, leafV]);
            }
          } else {
            flat.push([subK, subV]);
          }
        }
        sections.push({ name: k, entries: flat });
      } else {
        topScalar.push([k, v]);
      }
    }
    if (topScalar.length > 0) sections.unshift({ name: 'run', entries: topScalar });
    return sections;
  }, [primary, isMulti]);

  if (!compareData && loading) {
    return <div className="empty-state">Loading telemetry…</div>;
  }

  if (runs.length === 0) {
    return (
      <div className="empty-state">
        No training runs ingested yet. Push metrics to <span className="mono">/api/v1/ingest/runs/start</span> or select a run from the picker.
      </div>
    );
  }

  const getX = (row: Record<string, number | undefined>) =>
    xMode === 'wall' ? Number(row.wall_s ?? 0) : Number(row.timesteps ?? row.iteration ?? 0);

  const buildRunSeries = (
    metricKey: string,
    opts?: { axis?: 'left' | 'right'; scale?: number; format?: (v: number) => string; suffix?: string }
  ): MultiSeriesSpec[] => {
    const scale = opts?.scale ?? 1;
    return runs.map((r, idx) => ({
      id: `${r.run_id}:${metricKey}`,
      label: isMulti ? `${r.display_name}${opts?.suffix ? ` ${opts.suffix}` : ''}` : opts?.suffix || metricKey,
      color: RUN_PALETTE[idx % RUN_PALETTE.length],
      axis: opts?.axis ?? 'left',
      format: opts?.format,
      points: r.rows.map((row) => {
        const raw = row[metricKey];
        return {
          x: getX(row),
          y: typeof raw === 'number' && Number.isFinite(raw) ? raw * scale : null,
          iter: row.iteration,
        };
      }),
    }));
  };

  const markersForChart = (chartKey: string): ChartMarker[] => {
    const out: ChartMarker[] = [];
    for (const r of runs) {
      for (const m of r.alert_markers ?? []) {
        if (!chartMatchesMetric(chartKey, m.metric_key)) continue;
        out.push({
          id: m.id,
          x: xMode === 'wall' ? m.wall_s : m.timesteps,
          label: m.rule_name,
          highlighted: focusedAlert?.id === m.id,
        });
      }
    }
    return out;
  };

  // Build chart series for single vs multi-run mode
  const valueSeries: MultiSeriesSpec[] = isMulti
    ? buildRunSeries('ppo/ev_sparse', { format: (v) => v.toFixed(3) })
    : [
        ...buildRunSeries('ppo/ev_sparse', {
          axis: 'left',
          suffix: 'ev_sparse',
          format: (v) => v.toFixed(3),
        }),
        {
          ...buildRunSeries('ppo/goals_per_min', {
            axis: 'right',
            suffix: 'goals/min',
            format: (v) => v.toFixed(2),
          })[0],
          color: '#D8DCE3',
        },
      ];

  const leagueSeries: MultiSeriesSpec[] = buildRunSeries('league/main_winrate_vs_zoo', {
    axis: 'left',
    scale: 100,
    suffix: isMulti ? '' : 'vs Zoo',
    format: (v) => `${v.toFixed(1)}%`,
  });

  const stabilitySeries: MultiSeriesSpec[] = isMulti
    ? buildRunSeries('ppo/entropy', { format: (v) => v.toFixed(3) })
    : [
        ...buildRunSeries('ppo/approx_kl', {
          axis: 'left',
          suffix: 'approx_kl',
          format: (v) => v.toFixed(4),
        }),
        {
          ...buildRunSeries('ppo/entropy', {
            axis: 'right',
            suffix: 'entropy',
            format: (v) => v.toFixed(3),
          })[0],
          color: '#D8DCE3',
        },
      ];

  const throughputSeries: MultiSeriesSpec[] = isMulti
    ? buildRunSeries('perf/overall_sps', {
        format: (v) => Math.round(v).toLocaleString(),
      })
    : [
        ...buildRunSeries('perf/overall_sps', {
          suffix: 'overall',
          format: (v) => Math.round(v).toLocaleString(),
        }),
        {
          ...buildRunSeries('perf/collect_sps', {
            suffix: 'collect',
            format: (v) => Math.round(v).toLocaleString(),
          })[0],
          color: '#D8DCE3',
        },
        {
          ...buildRunSeries('perf/consume_sps', {
            suffix: 'consume',
            format: (v) => Math.round(v).toLocaleString(),
          })[0],
          color: '#8B929E',
        },
      ];

  return (
    <>
      {focusedAlert && (
        <div className="status-bar warn">
          <span>
            Alert crossing on <span className="mono">{focusedAlert.run_id}</span>:{' '}
            {focusedAlert.message}
          </span>
          <button type="button" className="btn-control" onClick={onClearFocusedAlert}>
            Dismiss Marker
          </button>
        </div>
      )}

      {/* Selected runs comparison bar */}
      {isMulti && (
        <div className="section-toolbar">
          <div className="run-pills-bar">
            {runs.map((r, idx) => (
              <span key={r.run_id} className="run-pill">
                <span
                  className="run-pill-swatch"
                  style={{ backgroundColor: RUN_PALETTE[idx % RUN_PALETTE.length] }}
                />
                <span className="mono">{r.display_name}</span>
                <span className={`status-chip ${r.summary.effective_status}`}>
                  {r.summary.effective_status}
                </span>
                <button
                  type="button"
                  className="run-pill-remove"
                  onClick={() => onRemoveRun(r.run_id)}
                  title="Remove from comparison"
                >
                  ×
                </button>
              </span>
            ))}
          </div>
          <button type="button" className="btn-control" onClick={onOpenPicker}>
            Edit Comparison
          </button>
        </div>
      )}

      {/* Single-Run 5-Card KPI Strip OR Multi-Run Comparison Table */}
      {!isMulti ? (
        <div className="summary-strip">
          <div className="kpi-card">
            <div className="kpi-label">
              <span>{primary.summary.progress_basis === 'wall' ? 'Wall / Steps' : 'Timesteps'}</span>
              <span className={`status-chip ${primary.summary.effective_status}`}>
                {primary.summary.effective_status}
              </span>
            </div>
            <div className="kpi-value">{formatSteps(primary.summary.timesteps)}</div>
            {primary.summary.progress_pct != null ? (
              <>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{ width: `${Math.min(100, primary.summary.progress_pct)}%` }}
                  />
                </div>
                <div className="kpi-meta">
                  <span>
                    {primary.summary.progress_basis === 'wall' && primary.summary.max_wall_seconds
                      ? `${formatDuration(primary.summary.wall_s)} / ${formatDuration(primary.summary.max_wall_seconds)}`
                      : `${formatPct(primary.summary.progress_pct, 1, false)} of ${formatSteps(primary.summary.target_timesteps)}`}
                  </span>
                  <span>
                    {primary.summary.eta_seconds && primary.summary.eta_seconds > 0
                      ? `ETA ${formatDuration(primary.summary.eta_seconds)}`
                      : formatAge(primary.summary.heartbeat_age_s)}
                  </span>
                </div>
              </>
            ) : (
              <div className="kpi-meta">
                <span>Iter {formatInteger(primary.summary.iteration)}</span>
                <span>{formatAge(primary.summary.heartbeat_age_s)}</span>
              </div>
            )}
          </div>

          <div className="kpi-card">
            <div className="kpi-label">Throughput</div>
            <div className="kpi-value">
              {formatInteger(primary.summary.steady_sps ?? primary.summary.latest['perf/overall_sps'])} SPS
            </div>
            <div className="kpi-meta">
              <span>Col {formatSteps(primary.summary.latest['perf/collect_sps'])}</span>
              <span>Lrn {formatSteps(primary.summary.latest['perf/consume_sps'])}</span>
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">Value EV</div>
            <div className="kpi-value">{formatFixed(primary.summary.latest['ppo/ev_sparse'], 3)}</div>
            <div className="kpi-meta">
              <span>Shape {formatFixed(primary.summary.latest['ppo/ev_shape'], 3)}</span>
              <span>{formatFixed(primary.summary.latest['ppo/goals_per_min'], 2)} g/m</span>
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">Zoo Winrate</div>
            <div className="kpi-value">
              {formatPct(primary.summary.latest['league/main_winrate_vs_zoo'], 1, true)}
            </div>
            <div className="kpi-meta">
              <span>Pool {formatInteger(primary.summary.latest['league/zoo_size'])}</span>
              <span>
                {formatInteger(primary.summary.latest['league/zoo_goals_for'])}–
                {formatInteger(primary.summary.latest['league/zoo_goals_against'])}
              </span>
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">Entropy / KL</div>
            <div className="kpi-value">
              {formatFixed(primary.summary.latest['ppo/entropy'], 2)}{' '}
              <span className="muted-text" style={{ fontSize: '15px', fontWeight: 500 }}>
                / {formatFixed(primary.summary.latest['ppo/approx_kl'], 4)}
              </span>
            </div>
            <div className="kpi-meta">
              <span>Clip {formatPct(primary.summary.latest['ppo/clip_fraction'], 1, true)}</span>
              <span>EntCoef {formatFixed(primary.summary.latest['ppo/ent_coef'], 4)}</span>
            </div>
          </div>
        </div>
      ) : (
        <div className="table-card">
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Status</th>
                  <th className="num">Steps</th>
                  <th className="num">Wall</th>
                  <th className="num">Steady SPS</th>
                  <th className="num">Value EV</th>
                  <th className="num">Zoo WR</th>
                  <th className="num">Entropy</th>
                  <th className="num">Approx KL</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r, idx) => (
                  <tr key={r.run_id}>
                    <td>
                      <span
                        className="run-pill-swatch"
                        style={{
                          display: 'inline-block',
                          marginRight: '8px',
                          backgroundColor: RUN_PALETTE[idx % RUN_PALETTE.length],
                        }}
                      />
                      <span className="mono">{r.display_name}</span>
                    </td>
                    <td>
                      <span className={`status-chip ${r.summary.effective_status}`}>
                        {r.summary.effective_status}
                      </span>
                    </td>
                    <td className="num">{formatSteps(r.summary.timesteps)}</td>
                    <td className="num muted-text">{formatDuration(r.summary.wall_s)}</td>
                    <td className="num">{formatInteger(r.summary.steady_sps)}</td>
                    <td className="num">{formatFixed(r.summary.latest['ppo/ev_sparse'], 3)}</td>
                    <td className="num">
                      {formatPct(r.summary.latest['league/main_winrate_vs_zoo'], 1, true)}
                    </td>
                    <td className="num">{formatFixed(r.summary.latest['ppo/entropy'], 2)}</td>
                    <td className="num">{formatFixed(r.summary.latest['ppo/approx_kl'], 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Chart Controls */}
      <div className="section-toolbar">
        <div className="section-label">{isMulti ? 'Overlaid Metrics' : 'Metrics'}</div>
        <div className="toolbar-group">
          {zoomXRange && (
            <button type="button" className="btn-control" onClick={() => setZoomXRange(null)}>
              Reset Zoom
            </button>
          )}
          <div className="segmented" role="group" aria-label="X Axis">
            <button
              type="button"
              className={`seg-btn ${xMode === 'steps' ? 'active' : ''}`}
              onClick={() => {
                setXMode('steps');
                setZoomXRange(null);
              }}
            >
              Steps
            </button>
            <button
              type="button"
              className={`seg-btn ${xMode === 'wall' ? 'active' : ''}`}
              onClick={() => {
                setXMode('wall');
                setZoomXRange(null);
              }}
            >
              Wall Time
            </button>
          </div>
          <div className="segmented" role="group" aria-label="Smoothing">
            <button
              type="button"
              className={`seg-btn ${emaAlpha === 0 ? 'active' : ''}`}
              onClick={() => setEmaAlpha(0)}
            >
              Raw
            </button>
            <button
              type="button"
              className={`seg-btn ${emaAlpha === 0.1 ? 'active' : ''}`}
              onClick={() => setEmaAlpha(0.1)}
            >
              EMA 0.1
            </button>
            <button
              type="button"
              className={`seg-btn ${emaAlpha === 0.03 ? 'active' : ''}`}
              onClick={() => setEmaAlpha(0.03)}
            >
              EMA 0.03
            </button>
          </div>
        </div>
      </div>

      {/* 2x2 Charts */}
      <div className="charts-grid">
        <TelemetryChart
          title={isMulti ? 'Value EV (ev_sparse)' : 'Value & Scoring'}
          xMode={xMode}
          emaAlpha={emaAlpha}
          zoomXRange={zoomXRange}
          onZoomXChange={setZoomXRange}
          series={valueSeries}
          markers={markersForChart('value')}
          highlighted={chartMatchesMetric('value', focusedAlert?.metric_key)}
        />

        <TelemetryChart
          title="League Winrate"
          xMode={xMode}
          emaAlpha={emaAlpha}
          zoomXRange={zoomXRange}
          onZoomXChange={setZoomXRange}
          leftDomain={[0, 100]}
          referenceLineLeft={{ value: 50, label: '50%' }}
          series={leagueSeries}
          markers={markersForChart('league')}
          highlighted={chartMatchesMetric('league', focusedAlert?.metric_key)}
        />

        <TelemetryChart
          title={isMulti ? 'Policy Entropy' : 'Policy Stability'}
          xMode={xMode}
          emaAlpha={emaAlpha}
          zoomXRange={zoomXRange}
          onZoomXChange={setZoomXRange}
          series={stabilitySeries}
          markers={markersForChart('stability')}
          highlighted={chartMatchesMetric('stability', focusedAlert?.metric_key)}
        />

        <TelemetryChart
          title="Throughput (SPS)"
          xMode={xMode}
          emaAlpha={emaAlpha}
          zoomXRange={zoomXRange}
          onZoomXChange={setZoomXRange}
          series={throughputSeries}
          markers={markersForChart('throughput')}
          highlighted={chartMatchesMetric('throughput', focusedAlert?.metric_key)}
        />
      </div>

      {/* Multi-Run Config Diff OR Single-Run Collapsible Config */}
      {isMulti ? (
        <div className="table-card">
          <div className="table-card-head">
            <span className="section-label">Config Differences</span>
            <span className="dim-text">
              {(compareData?.config_diff ?? []).length} differing keys
            </span>
          </div>
          {(compareData?.config_diff ?? []).length === 0 ? (
            <div className="empty-state" style={{ border: 'none' }}>
              Selected runs have identical hyperparameters.
            </div>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Parameter</th>
                    {runs.map((r, idx) => (
                      <th key={r.run_id} className="num">
                        <span
                          className="run-pill-swatch"
                          style={{
                            display: 'inline-block',
                            marginRight: '6px',
                            backgroundColor: RUN_PALETTE[idx % RUN_PALETTE.length],
                          }}
                        />
                        {r.display_name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(compareData?.config_diff ?? []).map((row) => (
                    <tr key={row.key}>
                      <td className="mono muted-text">{row.key}</td>
                      {runs.map((r) => (
                        <td key={r.run_id} className="num mono">
                          {renderVal(row.values[r.run_id])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : (
        <div className="accordion-card">
          <button
            type="button"
            className="accordion-trigger"
            onClick={() => setConfigOpen((prev) => !prev)}
            aria-expanded={configOpen}
          >
            <span>Run Configuration</span>
            <span className="muted-text mono">
              {configGroups.length > 0 ? (configOpen ? '− Collapse' : '+ Expand') : 'Not recorded'}
            </span>
          </button>
          {configOpen &&
            (configGroups.length > 0 ? (
              <div className="config-sections">
                {configGroups.map((grp) => (
                  <div key={grp.name} className="config-group">
                    <div className="config-group-title">{grp.name}</div>
                    <table className="kv-table">
                      <tbody>
                        {grp.entries.map(([k, v]) => (
                          <tr key={k}>
                            <td className="kv-key">{k}</td>
                            <td className="kv-val">{renderVal(v)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ))}
              </div>
            ) : (
              <div className="empty-state" style={{ border: 'none', borderTop: '1px solid #232730' }}>
                No configuration recorded for this run.
              </div>
            ))}
        </div>
      )}
    </>
  );
};
