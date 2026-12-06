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
  if (chartKey === 'hw_power') {
    return (
      metricKey.startsWith('hw/gpu_power') ||
      metricKey.startsWith('hw/gpu_clock') ||
      metricKey.startsWith('hw/gpu_temp')
    );
  }
  if (chartKey === 'hw_util') {
    return (
      metricKey.startsWith('hw/gpu_util') ||
      metricKey.startsWith('hw/cpu_') ||
      metricKey.startsWith('hw/ram_') ||
      metricKey.startsWith('hw/gpu_mem')
    );
  }
  return false;
}

function formatHwHeaderSummary(hw: Record<string, number> | undefined): string {
  if (!hw) return '';
  const parts: string[] = [];
  if (typeof hw['hw/gpu_util_pct'] === 'number') {
    parts.push(`GPU ${Math.round(hw['hw/gpu_util_pct'])}%`);
  }
  if (typeof hw['hw/gpu_power_w'] === 'number') {
    const pwr = Math.round(hw['hw/gpu_power_w']);
    const lim = hw['hw/gpu_power_limit_w'];
    parts.push(typeof lim === 'number' && lim > 0 ? `${pwr}/${Math.round(lim)}W` : `${pwr}W`);
  }
  if (typeof hw['hw/gpu_clock_mhz'] === 'number') {
    parts.push(`${Math.round(hw['hw/gpu_clock_mhz']).toLocaleString()} MHz`);
  }
  if (typeof hw['hw/gpu_temp_c'] === 'number') {
    parts.push(`${Math.round(hw['hw/gpu_temp_c'])}°C`);
  }
  if (typeof hw['hw/gpu_mem_used_gb'] === 'number') {
    const used = hw['hw/gpu_mem_used_gb'].toFixed(1);
    const tot = hw['hw/gpu_mem_total_gb'];
    parts.push(typeof tot === 'number' && tot > 0 ? `VRAM ${used}/${tot.toFixed(0)}G` : `VRAM ${used}G`);
  }
  if (typeof hw['hw/cpu_util_pct'] === 'number') {
    const cpuPct = Math.round(hw['hw/cpu_util_pct']);
    const act = hw['hw/cpu_cores_active'];
    const cor = hw['hw/cpu_cores'];
    if (typeof act === 'number' && typeof cor === 'number' && cor > 0) {
      parts.push(`CPU ${cpuPct}% (${act.toFixed(1)}/${cor.toFixed(0)}c)`);
    } else {
      parts.push(`CPU ${cpuPct}%`);
    }
  }
  return parts.join(' · ');
}

function stripCommonRunPrefix(names: string[]): string[] {
  if (names.length < 2) return names;
  let prefix = names[0];
  for (let i = 1; i < names.length; i++) {
    while (prefix.length > 0 && !names[i].startsWith(prefix)) {
      prefix = prefix.slice(0, -1);
    }
  }
  // Snap prefix back to a clean delimiter (- or _) so we never split mid-word
  const cut = Math.max(prefix.lastIndexOf('-'), prefix.lastIndexOf('_'));
  if (cut < 3) return names;
  const trimmed = prefix.slice(0, cut + 1);
  const res = names.map((n) => n.slice(trimmed.length));
  return res.every((r) => r.length >= 3) ? res : names;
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
  const [chainLineage, setChainLineage] = useState<boolean>(false);
  const [zoomXRange, setZoomXRange] = useState<[number, number] | null>(null);
  const [hwOpen, setHwOpen] = useState<boolean>(false);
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

  // Short legend labels with shared prefix stripped in multi-run mode
  const shortRunNames = isMulti
    ? stripCommonRunPrefix(runs.map((r) => r.display_name))
    : runs.map((r) => r.display_name);

  // Compute lineage X offsets when comparing parent + child runs
  const runById = new Map(runs.map((r) => [r.run_id, r]));
  const lineageOffsetFor = (run: RunCompareEntry, visited = new Set<string>()): number => {
    if (!run.parent_run_id || visited.has(run.run_id)) return 0;
    const parent = runById.get(run.parent_run_id);
    if (!parent) return 0;
    visited.add(run.run_id);
    const parentBase = lineageOffsetFor(parent, visited);
    if (xMode === 'wall') {
      return parentBase + Number(parent.summary.wall_s ?? 0);
    }
    const stepOff =
      run.parent_step != null && run.parent_step > 0
        ? run.parent_step
        : Number(parent.summary.timesteps ?? 0);
    return parentBase + stepOff;
  };
  const lineageOffsets = new Map(runs.map((r) => [r.run_id, lineageOffsetFor(r)]));
  const hasLineageChain = isMulti && runs.some((r) => (lineageOffsets.get(r.run_id) ?? 0) > 0);
  const effectiveChain = chainLineage && hasLineageChain;

  // Compute shared overlap span across compared runs (for one-click Fit Overlap)
  const runMaxXs = runs
    .map((r) => (r.rows.length > 0 ? getX(r.rows[r.rows.length - 1]) : 0))
    .filter((v) => v > 0);
  const minRunSpan = runMaxXs.length >= 2 ? Math.min(...runMaxXs) : 0;
  const maxRunSpan = runMaxXs.length >= 2 ? Math.max(...runMaxXs) : 0;
  const canFitOverlap = isMulti && !effectiveChain && minRunSpan > 0 && maxRunSpan > minRunSpan * 1.2;

  const buildRunSeries = (
    metricKey: string,
    opts?: {
      axis?: 'left' | 'right';
      scale?: number;
      format?: (v: number) => string;
      suffix?: string;
      skipWarmupIters?: number;
      sparse?: boolean;
    }
  ): MultiSeriesSpec[] => {
    const scale = opts?.scale ?? 1;
    const skipWarmup = opts?.skipWarmupIters ?? 0;
    const sparse = opts?.sparse ?? false;
    return runs.map((r, idx) => {
      const xOff = effectiveChain ? (lineageOffsets.get(r.run_id) ?? 0) : 0;
      let srcRows =
        skipWarmup > 0 && r.rows.length > skipWarmup + 3
          ? r.rows.filter((row) => (row.iteration ?? 0) > skipWarmup)
          : r.rows;
      if (sparse) {
        srcRows = srcRows.filter((row) => {
          const raw = row[metricKey];
          return typeof raw === 'number' && Number.isFinite(raw);
        });
      }
      return {
        id: `${r.run_id}:${metricKey}`,
        label: isMulti
          ? `${shortRunNames[idx]}${opts?.suffix ? ` ${opts.suffix}` : ''}`
          : opts?.suffix || metricKey,
        color: RUN_PALETTE[idx % RUN_PALETTE.length],
        axis: opts?.axis ?? 'left',
        format: opts?.format,
        points: srcRows.map((row) => {
          const raw = row[metricKey];
          return {
            x: getX(row) + xOff,
            y: typeof raw === 'number' && Number.isFinite(raw) ? raw * scale : null,
            iter: row.iteration,
          };
        }),
      };
    });
  };

  const markersForChart = (chartKey: string): ChartMarker[] => {
    const out: ChartMarker[] = [];
    runs.forEach((r, idx) => {
      const xOff = effectiveChain ? (lineageOffsets.get(r.run_id) ?? 0) : 0;
      const runColor = RUN_PALETTE[idx % RUN_PALETTE.length];
      for (const m of r.alert_markers ?? []) {
        if (!chartMatchesMetric(chartKey, m.metric_key)) continue;
        // Hide acknowledged alerts unless explicitly focused from the Alerts drawer
        if (m.acknowledged && focusedAlert?.id !== m.id) continue;
        out.push({
          id: m.id,
          x: (xMode === 'wall' ? m.wall_s : m.timesteps) + xOff,
          label: m.rule_name,
          color: runColor,
          highlighted: focusedAlert?.id === m.id,
        });
      }
    });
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
        skipWarmupIters: 2,
      })
    : [
        ...buildRunSeries('perf/overall_sps', {
          suffix: 'overall',
          format: (v) => Math.round(v).toLocaleString(),
          skipWarmupIters: 2,
        }),
        {
          ...buildRunSeries('perf/collect_sps', {
            suffix: 'collect',
            format: (v) => Math.round(v).toLocaleString(),
            skipWarmupIters: 2,
          })[0],
          color: '#D8DCE3',
        },
        {
          ...buildRunSeries('perf/consume_sps', {
            suffix: 'consume',
            format: (v) => Math.round(v).toLocaleString(),
            skipWarmupIters: 2,
          })[0],
          color: '#8B929E',
        },
      ];

  const hasHardware = runs.some(
    (r) =>
      Object.keys(r.summary.hardware ?? {}).length > 0 ||
      r.rows.some((row) =>
        Object.keys(row).some((k) => k.startsWith('hw/') && typeof row[k] === 'number')
      )
  );
  const effectiveHwOpen = hwOpen || Boolean(focusedAlert?.metric_key?.startsWith('hw/'));
  const primaryHw = primary.summary.hardware ?? {};
  const primaryTdpLimit =
    typeof primaryHw['hw/gpu_power_limit_w'] === 'number' && primaryHw['hw/gpu_power_limit_w'] > 0
      ? primaryHw['hw/gpu_power_limit_w']
      : null;
  const hwHeaderSummary = isMulti
    ? `${runs.filter((r) => Object.keys(r.summary.hardware ?? {}).length > 0).length}/${runs.length} runs reporting`
    : formatHwHeaderSummary(primaryHw);

  const hwPowerSeries: MultiSeriesSpec[] = !hasHardware
    ? []
    : isMulti
      ? buildRunSeries('hw/gpu_power_w', {
          format: (v) => `${Math.round(v)} W`,
          sparse: true,
        })
      : [
          ...buildRunSeries('hw/gpu_power_w', {
            axis: 'left',
            suffix: 'power',
            format: (v) => `${Math.round(v)} W`,
            sparse: true,
          }),
          {
            ...buildRunSeries('hw/gpu_clock_mhz', {
              axis: 'right',
              suffix: 'clock',
              format: (v) => `${Math.round(v).toLocaleString()} MHz`,
              sparse: true,
            })[0],
            color: '#D8DCE3',
          },
        ];

  const hwUtilSeries: MultiSeriesSpec[] = !hasHardware
    ? []
    : isMulti
      ? buildRunSeries('hw/cpu_util_pct', {
          format: (v) => `${v.toFixed(1)}%`,
          sparse: true,
        })
      : [
          ...buildRunSeries('hw/gpu_util_pct', {
            axis: 'left',
            suffix: 'GPU',
            format: (v) => `${v.toFixed(0)}%`,
            sparse: true,
          }),
          {
            ...buildRunSeries('hw/cpu_util_pct', {
              axis: 'right',
              suffix: 'CPU',
              format: (v) => `${v.toFixed(1)}%`,
              sparse: true,
            })[0],
            color: '#D8DCE3',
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
        <div className="section-label">
          {isMulti
            ? effectiveChain
              ? 'Chained Lineage Metrics'
              : 'Overlaid Metrics'
            : 'Metrics'}
        </div>
        <div className="toolbar-group">
          {zoomXRange && (
            <button type="button" className="btn-control" onClick={() => setZoomXRange(null)}>
              Reset Zoom
            </button>
          )}
          {canFitOverlap && (
            <button
              type="button"
              className={`btn-control ${zoomXRange && Math.abs(zoomXRange[1] - minRunSpan) < minRunSpan * 0.02 ? 'active' : ''}`}
              onClick={() => setZoomXRange([0, minRunSpan])}
              title="Zoom X-axis to the shared step/time range of the shortest compared run"
            >
              Fit Overlap
            </button>
          )}
          {hasLineageChain && (
            <button
              type="button"
              className={`btn-control ${effectiveChain ? 'active' : ''}`}
              onClick={() => {
                setChainLineage((prev) => !prev);
                setZoomXRange(null);
              }}
              title="Offset child runs to continue directly from their parent's branch step"
            >
              Chain Lineage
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

      {/* Collapsible Hardware Telemetry (GPU Power/TDP, Clocks, Temp, VRAM, Container CPU & RAM) */}
      {hasHardware && (
        <div className="accordion-card">
          <button
            type="button"
            className="accordion-trigger"
            onClick={() => setHwOpen((prev) => !prev)}
            aria-expanded={effectiveHwOpen}
          >
            <span>Hardware Telemetry</span>
            <span
              className="muted-text mono tabular"
              style={{ display: 'inline-flex', alignItems: 'center', gap: '14px', flexWrap: 'wrap' }}
            >
              {hwHeaderSummary && <span style={{ color: '#D8DCE3' }}>{hwHeaderSummary}</span>}
              <span>{effectiveHwOpen ? '− Collapse' : '+ Expand'}</span>
            </span>
          </button>

          {effectiveHwOpen && (
            <div
              style={{
                padding: '14px 16px 16px',
                borderTop: '1px solid #232730',
                background: '#08090B',
                display: 'flex',
                flexDirection: 'column',
                gap: '14px',
              }}
            >
              {!isMulti ? (
                <div className="bm-stats-4">
                  <div className="kpi-card">
                    <div className="kpi-label">
                      <span>GPU Load &amp; Clock</span>
                      {primary.gpu_name && (
                        <span className="dim-text" style={{ textTransform: 'none', fontWeight: 400 }}>
                          {primary.gpu_name.replace(/^NVIDIA\s+/i, '')}
                        </span>
                      )}
                    </div>
                    <div className="kpi-value">
                      {primaryHw['hw/gpu_util_pct'] != null
                        ? `${Math.round(primaryHw['hw/gpu_util_pct'])}%`
                        : '—'}
                    </div>
                    <div className="kpi-meta">
                      <span>
                        {primaryHw['hw/gpu_clock_mhz'] != null
                          ? `${Math.round(primaryHw['hw/gpu_clock_mhz']).toLocaleString()} MHz`
                          : 'Clock —'}
                      </span>
                      <span>
                        {primaryHw['hw/gpu_temp_c'] != null
                          ? `${Math.round(primaryHw['hw/gpu_temp_c'])}°C`
                          : 'Temp —'}
                      </span>
                    </div>
                  </div>

                  <div className="kpi-card">
                    <div className="kpi-label">Power / TDP</div>
                    <div className="kpi-value">
                      {primaryHw['hw/gpu_power_w'] != null
                        ? `${Math.round(primaryHw['hw/gpu_power_w'])} W`
                        : '—'}
                      {primaryTdpLimit != null && (
                        <span className="muted-text" style={{ fontSize: '14px', fontWeight: 500 }}>
                          {' '}
                          / {Math.round(primaryTdpLimit)}W
                        </span>
                      )}
                    </div>
                    {primaryHw['hw/gpu_power_pct'] != null && (
                      <div className="progress-track">
                        <div
                          className="progress-fill"
                          style={{ width: `${Math.min(100, Math.max(0, primaryHw['hw/gpu_power_pct']))}%` }}
                        />
                      </div>
                    )}
                    <div className="kpi-meta">
                      <span>
                        {primaryHw['hw/gpu_power_pct'] != null
                          ? `${primaryHw['hw/gpu_power_pct'].toFixed(0)}% of TDP`
                          : 'TDP —'}
                      </span>
                      <span>
                        {primaryTdpLimit != null && primaryHw['hw/gpu_power_w'] != null
                          ? `${Math.max(0, Math.round(primaryTdpLimit - primaryHw['hw/gpu_power_w']))}W headroom`
                          : ''}
                      </span>
                    </div>
                  </div>

                  <div className="kpi-card">
                    <div className="kpi-label">CPU Load</div>
                    <div className="kpi-value">
                      {primaryHw['hw/cpu_util_pct'] != null
                        ? `${primaryHw['hw/cpu_util_pct'].toFixed(0)}%`
                        : '—'}
                    </div>
                    {primaryHw['hw/cpu_util_pct'] != null && (
                      <div className="progress-track">
                        <div
                          className="progress-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, primaryHw['hw/cpu_util_pct']))}%`,
                            background: '#D8DCE3',
                          }}
                        />
                      </div>
                    )}
                    <div className="kpi-meta">
                      <span>
                        {primaryHw['hw/cpu_cores_active'] != null && primaryHw['hw/cpu_cores'] != null
                          ? `${primaryHw['hw/cpu_cores_active'].toFixed(1)} / ${primaryHw['hw/cpu_cores'].toFixed(0)} vCPU`
                          : primaryHw['hw/cpu_cores'] != null
                            ? `${primaryHw['hw/cpu_cores'].toFixed(0)} vCPU`
                            : 'vCPU —'}
                      </span>
                      <span>
                        {primaryHw['hw/ram_used_gb'] != null
                          ? primaryHw['hw/ram_total_gb'] != null
                            ? `RAM ${primaryHw['hw/ram_used_gb'].toFixed(1)}/${primaryHw['hw/ram_total_gb'].toFixed(0)}G`
                            : `RAM ${primaryHw['hw/ram_used_gb'].toFixed(1)}G`
                          : ''}
                      </span>
                    </div>
                  </div>

                  <div className="kpi-card">
                    <div className="kpi-label">VRAM</div>
                    <div className="kpi-value">
                      {primaryHw['hw/gpu_mem_used_gb'] != null
                        ? `${primaryHw['hw/gpu_mem_used_gb'].toFixed(1)} GB`
                        : '—'}
                      {primaryHw['hw/gpu_mem_total_gb'] != null && (
                        <span className="muted-text" style={{ fontSize: '14px', fontWeight: 500 }}>
                          {' '}
                          / {primaryHw['hw/gpu_mem_total_gb'].toFixed(0)}G
                        </span>
                      )}
                    </div>
                    {primaryHw['hw/gpu_mem_used_gb'] != null &&
                      primaryHw['hw/gpu_mem_total_gb'] != null &&
                      primaryHw['hw/gpu_mem_total_gb'] > 0 && (
                        <div className="progress-track">
                          <div
                            className="progress-fill"
                            style={{
                              width: `${Math.min(
                                100,
                                (100 * primaryHw['hw/gpu_mem_used_gb']) /
                                  primaryHw['hw/gpu_mem_total_gb']
                              )}%`,
                              background: '#8B929E',
                            }}
                          />
                        </div>
                      )}
                    <div className="kpi-meta">
                      <span>
                        {primaryHw['hw/gpu_mem_used_gb'] != null &&
                        primaryHw['hw/gpu_mem_total_gb'] != null &&
                        primaryHw['hw/gpu_mem_total_gb'] > 0
                          ? `${(
                              (100 * primaryHw['hw/gpu_mem_used_gb']) /
                              primaryHw['hw/gpu_mem_total_gb']
                            ).toFixed(0)}% used`
                          : ''}
                      </span>
                      <span>
                        {primaryHw['hw/gpu_mem_used_gb'] != null &&
                        primaryHw['hw/gpu_mem_total_gb'] != null
                          ? `${Math.max(
                              0,
                              primaryHw['hw/gpu_mem_total_gb'] - primaryHw['hw/gpu_mem_used_gb']
                            ).toFixed(1)}G free`
                          : ''}
                      </span>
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
                          <th>GPU</th>
                          <th className="num">GPU Util</th>
                          <th className="num">Power / TDP</th>
                          <th className="num">SM Clock</th>
                          <th className="num">Temp</th>
                          <th className="num">VRAM</th>
                          <th className="num">CPU Util</th>
                          <th className="num">vCPU Active</th>
                          <th className="num">RAM</th>
                        </tr>
                      </thead>
                      <tbody>
                        {runs.map((r, idx) => {
                          const hw = r.summary.hardware ?? {};
                          return (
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
                              <td className="muted-text">
                                {r.gpu_name ? r.gpu_name.replace(/^NVIDIA\s+/i, '') : '—'}
                              </td>
                              <td className="num">
                                {hw['hw/gpu_util_pct'] != null
                                  ? `${Math.round(hw['hw/gpu_util_pct'])}%`
                                  : '—'}
                              </td>
                              <td className="num">
                                {hw['hw/gpu_power_w'] != null
                                  ? hw['hw/gpu_power_limit_w'] != null
                                    ? `${Math.round(hw['hw/gpu_power_w'])}/${Math.round(hw['hw/gpu_power_limit_w'])}W`
                                    : `${Math.round(hw['hw/gpu_power_w'])}W`
                                  : '—'}
                              </td>
                              <td className="num">
                                {hw['hw/gpu_clock_mhz'] != null
                                  ? `${Math.round(hw['hw/gpu_clock_mhz']).toLocaleString()} MHz`
                                  : '—'}
                              </td>
                              <td className="num">
                                {hw['hw/gpu_temp_c'] != null
                                  ? `${Math.round(hw['hw/gpu_temp_c'])}°C`
                                  : '—'}
                              </td>
                              <td className="num">
                                {hw['hw/gpu_mem_used_gb'] != null
                                  ? hw['hw/gpu_mem_total_gb'] != null
                                    ? `${hw['hw/gpu_mem_used_gb'].toFixed(1)}/${hw['hw/gpu_mem_total_gb'].toFixed(0)}G`
                                    : `${hw['hw/gpu_mem_used_gb'].toFixed(1)}G`
                                  : '—'}
                              </td>
                              <td className="num">
                                {hw['hw/cpu_util_pct'] != null
                                  ? `${hw['hw/cpu_util_pct'].toFixed(0)}%`
                                  : '—'}
                              </td>
                              <td className="num">
                                {hw['hw/cpu_cores_active'] != null && hw['hw/cpu_cores'] != null
                                  ? `${hw['hw/cpu_cores_active'].toFixed(1)}/${hw['hw/cpu_cores'].toFixed(0)}`
                                  : '—'}
                              </td>
                              <td className="num">
                                {hw['hw/ram_used_gb'] != null
                                  ? hw['hw/ram_total_gb'] != null
                                    ? `${hw['hw/ram_used_gb'].toFixed(1)}/${hw['hw/ram_total_gb'].toFixed(0)}G`
                                    : `${hw['hw/ram_used_gb'].toFixed(1)}G`
                                  : '—'}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="charts-grid">
                <TelemetryChart
                  title={isMulti ? 'GPU Power (W)' : 'GPU Power & Clock'}
                  xMode={xMode}
                  emaAlpha={emaAlpha}
                  zoomXRange={zoomXRange}
                  onZoomXChange={setZoomXRange}
                  referenceLineLeft={
                    !isMulti && primaryTdpLimit != null
                      ? { value: primaryTdpLimit, label: `TDP ${Math.round(primaryTdpLimit)}W` }
                      : undefined
                  }
                  series={hwPowerSeries}
                  markers={markersForChart('hw_power')}
                  highlighted={chartMatchesMetric('hw_power', focusedAlert?.metric_key)}
                />

                <TelemetryChart
                  title={isMulti ? 'CPU Utilization (%)' : 'Compute Utilization'}
                  xMode={xMode}
                  emaAlpha={emaAlpha}
                  zoomXRange={zoomXRange}
                  onZoomXChange={setZoomXRange}
                  leftDomain={[0, 100]}
                  rightDomain={!isMulti ? [0, 100] : undefined}
                  series={hwUtilSeries}
                  markers={markersForChart('hw_util')}
                  highlighted={chartMatchesMetric('hw_util', focusedAlert?.metric_key)}
                />
              </div>
            </div>
          )}
        </div>
      )}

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
                    <th style={runs.length === 2 ? { width: '24%' } : undefined}>Parameter</th>
                    {runs.map((r, idx) => {
                      const isTwo = runs.length === 2;
                      const alignStyle: React.CSSProperties | undefined = isTwo
                        ? idx === 0
                          ? {
                              width: '38%',
                              textAlign: 'right',
                              paddingRight: '20px',
                              borderRight: '1px solid #232730',
                            }
                          : {
                              width: '38%',
                              textAlign: 'left',
                              paddingLeft: '20px',
                            }
                        : undefined;
                      return (
                        <th
                          key={r.run_id}
                          className={isTwo && idx === 1 ? undefined : 'num'}
                          style={alignStyle}
                        >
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
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  {(compareData?.config_diff ?? []).map((row) => (
                    <tr key={row.key}>
                      <td className="mono muted-text">{row.key}</td>
                      {runs.map((r, idx) => {
                        const isTwo = runs.length === 2;
                        const cellStyle: React.CSSProperties | undefined = isTwo
                          ? idx === 0
                            ? {
                                textAlign: 'right',
                                paddingRight: '20px',
                                borderRight: '1px solid #232730',
                              }
                            : {
                                textAlign: 'left',
                                paddingLeft: '20px',
                              }
                          : undefined;
                        return (
                          <td
                            key={r.run_id}
                            className={isTwo && idx === 1 ? 'mono' : 'num mono'}
                            style={cellStyle}
                          >
                            {renderVal(row.values[r.run_id])}
                          </td>
                        );
                      })}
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
