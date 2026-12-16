import React, { useMemo, useState } from 'react';
import {
  RUN_PALETTE,
  formatAge,
  formatDuration,
  formatFixed,
  formatInteger,
  formatPct,
  formatSteps,
  shortOpponentName,
} from '../format';
import type {
  AlertEvent,
  CompareRunsResponse,
  LeagueCompareResponse,
  RunCompareEntry,
} from '../types';
import { TelemetryChart, type ChartMarker, type MultiSeriesSpec } from './TelemetryChart';

interface TrainingViewProps {
  compareData: CompareRunsResponse | null;
  leagueCompare?: LeagueCompareResponse | null;
  selectedRunIds: string[];
  runsLoaded?: boolean;
  totalRunCount?: number;
  primaryRunName?: string;
  errorBanner?: string | null;
  focusedAlert: AlertEvent | null;
  unreadAlerts?: number;
  onClearFocusedAlert: () => void;
  onRemoveRun: (runId: string) => void;
  onOpenPicker: () => void;
  onOpenAlerts?: () => void;
  onRetry?: () => void;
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
  if (chartKey === 'value') {
    return (
      metricKey.includes('ev_sparse') ||
      metricKey.includes('goals_per_min') ||
      metricKey === 'run/status' ||
      metricKey === 'run/eta_seconds'
    );
  }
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
  if (chartKey === 'exit_h2h') {
    return metricKey.startsWith('exit/h2h_') || metricKey.startsWith('exit/search_');
  }
  if (chartKey === 'exit_refine') {
    return (
      metricKey.startsWith('exit/refine_') ||
      metricKey.startsWith('exit/keep_rate') ||
      metricKey.startsWith('exit/ppo_aux_')
    );
  }
  return false;
}

function getExitCfg(run: RunCompareEntry): Record<string, unknown> | null {
  const raw = (run.config as Record<string, unknown> | undefined)?.exit;
  return raw && typeof raw === 'object' && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : null;
}

function formatExitHeaderSummary(run: RunCompareEntry): string {
  const ex = run.summary.exit;
  const ecfg = getExitCfg(run);
  const maxPhases =
    typeof ecfg?.max_phases === 'number' && ecfg.max_phases > 0 ? ecfg.max_phases : null;

  if (!ex || ex.rounds === 0) {
    if (ecfg?.enabled) {
      const firstStep =
        typeof ecfg.first_trigger_step === 'number' ? ecfg.first_trigger_step : null;
      const interval = typeof ecfg.interval_steps === 'number' ? ecfg.interval_steps : null;
      const parts = ['Armed'];
      if (firstStep != null) parts.push(`First @ ${formatSteps(firstStep)}`);
      if (interval != null) parts.push(`every ${formatSteps(interval)}`);
      if (maxPhases != null) parts.push(`0/${maxPhases}`);
      return parts.join(' · ');
    }
    return '';
  }

  const lat = ex.latest ?? {};
  const parts: string[] = [];
  parts.push(maxPhases ? `Rounds ${ex.rounds}/${maxPhases}` : `Rounds ${ex.rounds}`);
  parts.push(`${ex.accepted}/${ex.rounds} accepted`);
  if (typeof lat['exit/h2h_win_rate'] === 'number') {
    parts.push(`H2H ${(lat['exit/h2h_win_rate'] * 100).toFixed(1)}%`);
  }
  const qg = lat['exit/search_kept_mean_q_gain'] ?? lat['exit/search_mean_q_gain'];
  if (typeof qg === 'number') {
    parts.push(`Q ${qg >= 0 ? '+' : ''}${qg.toFixed(4)}`);
  }
  if (typeof lat['exit/refine_kl_anchor_end'] === 'number') {
    parts.push(`KL ${lat['exit/refine_kl_anchor_end'].toFixed(4)}`);
  }
  if (typeof lat['exit/time_total_s'] === 'number') {
    parts.push(formatDuration(lat['exit/time_total_s']));
  }
  return parts.join(' · ');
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
  leagueCompare,
  selectedRunIds,
  runsLoaded = true,
  totalRunCount = 0,
  primaryRunName = '',
  errorBanner = null,
  focusedAlert,
  unreadAlerts = 0,
  onClearFocusedAlert,
  onRemoveRun,
  onOpenPicker,
  onOpenAlerts,
  onRetry,
  loading,
}) => {
  const [xMode, setXMode] = useState<'steps' | 'wall'>('steps');
  const [emaAlpha, setEmaAlpha] = useState<number>(0.1);
  const [chainLineage, setChainLineage] = useState<boolean>(false);
  const [zoomXRange, setZoomXRange] = useState<[number, number] | null>(null);
  const [exitOpen, setExitOpen] = useState<boolean | null>(null);
  const [showExitMarkers, setShowExitMarkers] = useState<boolean>(true);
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

  if (!runsLoaded) {
    return <div className="empty-state">Loading runs…</div>;
  }

  if (runs.length === 0) {
    if (selectedRunIds.length > 0) {
      if (errorBanner && !loading) {
        return (
          <div className="empty-state" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '10px' }}>
            <div>
              Unable to load telemetry for <span className="mono">{primaryRunName || selectedRunIds[0]}</span>.
            </div>
            {onRetry && (
              <button type="button" className="btn-control" onClick={onRetry}>
                Retry
              </button>
            )}
          </div>
        );
      }
      return (
        <div className="empty-state">
          Loading telemetry for <span className="mono">{primaryRunName || selectedRunIds[0]}</span>…
        </div>
      );
    }

    if (totalRunCount > 0) {
      return (
        <div className="empty-state" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '10px' }}>
          <div>Select a run from the picker to view training telemetry.</div>
          <button type="button" className="btn-control" onClick={onOpenPicker}>
            Open Run Picker
          </button>
        </div>
      );
    }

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

  // Compute full-ancestry lineage X offsets (walking all ancestor runs + checkpoints on backend)
  const runById = new Map(runs.map((r) => [r.run_id, r]));
  const localFallbackOffset = (
    run: RunCompareEntry,
    axis: 'steps' | 'wall',
    visited = new Set<string>()
  ): number => {
    if (!run.parent_run_id || visited.has(run.run_id)) return 0;
    const parent = runById.get(run.parent_run_id);
    if (!parent) return 0;
    visited.add(run.run_id);
    const parentBase = localFallbackOffset(parent, axis, visited);
    if (axis === 'wall') {
      return parentBase + Number(parent.summary.wall_s ?? 0);
    }
    const stepOff =
      run.parent_step != null && run.parent_step > 0
        ? run.parent_step
        : Number(parent.summary.timesteps ?? 0);
    return parentBase + stepOff;
  };
  const lineageStepOffsets = new Map(
    runs.map((r) => [
      r.run_id,
      typeof r.lineage_step_offset === 'number'
        ? r.lineage_step_offset
        : localFallbackOffset(r, 'steps'),
    ])
  );
  const lineageWallOffsets = new Map(
    runs.map((r) => [
      r.run_id,
      typeof r.lineage_wall_offset === 'number'
        ? r.lineage_wall_offset
        : localFallbackOffset(r, 'wall'),
    ])
  );
  const lineageOffsets = xMode === 'wall' ? lineageWallOffsets : lineageStepOffsets;
  const distinctLineageStepOffsets = new Set(
    runs.map((r) => Math.round(lineageStepOffsets.get(r.run_id) ?? 0))
  );
  const hasLineageChain = isMulti && distinctLineageStepOffsets.size > 1;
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

  const hasExitPhases = runs.some((r) => (r.exit_phases?.length ?? 0) > 0);
  const hasExit = runs.some(
    (r) =>
      (r.exit_phases?.length ?? 0) > 0 ||
      r.summary.exit != null ||
      Boolean(getExitCfg(r)?.enabled)
  );
  const effectiveExitOpen =
    Boolean(focusedAlert?.metric_key?.startsWith('exit/')) ||
    (exitOpen !== null ? exitOpen : hasExitPhases);

  const buildExitSeries = (
    metricKey: string,
    opts?: {
      fallbackKey?: string;
      axis?: 'left' | 'right';
      scale?: number;
      format?: (v: number) => string;
      suffix?: string;
    }
  ): MultiSeriesSpec[] => {
    const scale = opts?.scale ?? 1;
    return runs.map((r, idx) => {
      const xOff = effectiveChain ? (lineageOffsets.get(r.run_id) ?? 0) : 0;
      const phases = r.exit_phases ?? [];
      return {
        id: `${r.run_id}:exit:${metricKey}`,
        label: isMulti
          ? `${shortRunNames[idx]}${opts?.suffix ? ` ${opts.suffix}` : ''}`
          : opts?.suffix || metricKey,
        color: RUN_PALETTE[idx % RUN_PALETTE.length],
        axis: opts?.axis ?? 'left',
        format: opts?.format,
        points: phases
          .map((row) => {
            const raw =
              typeof row[metricKey] === 'number'
                ? row[metricKey]
                : opts?.fallbackKey && typeof row[opts.fallbackKey] === 'number'
                  ? row[opts.fallbackKey]
                  : undefined;
            if (typeof raw !== 'number' || !Number.isFinite(raw)) return null;
            const rd = row['exit/round'];
            return {
              x: getX(row) + xOff,
              y: raw * scale,
              iter: row.iteration,
              label: typeof rd === 'number' ? `MuZero R${Math.round(rd)}` : undefined,
            };
          })
          .filter((p): p is NonNullable<typeof p> => p !== null),
      };
    });
  };

  const exitPhaseMarkers: ChartMarker[] = (() => {
    if (!showExitMarkers || !hasExitPhases) return [];
    const out: ChartMarker[] = [];
    runs.forEach((r, idx) => {
      const xOff = effectiveChain ? (lineageOffsets.get(r.run_id) ?? 0) : 0;
      for (const p of r.exit_phases ?? []) {
        const rd = typeof p['exit/round'] === 'number' ? Math.round(p['exit/round']) : null;
        const acc = Number(p['exit/accepted'] ?? 0) >= 0.5;
        out.push({
          id: `exit:${r.run_id}:${p.iteration}`,
          x: getX(p) + xOff,
          label: `${isMulti ? `${shortRunNames[idx]} ` : ''}R${rd ?? '?'} ${acc ? '✓' : '✕'}`,
          color: acc ? (isMulti ? RUN_PALETTE[idx % RUN_PALETTE.length] : '#F59E2D') : '#6B7280',
          highlighted: false,
        });
      }
    });
    return out;
  })();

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
    if (
      showExitMarkers &&
      hasExitPhases &&
      (chartKey === 'value' ||
        chartKey === 'league' ||
        chartKey === 'stability' ||
        chartKey === 'throughput')
    ) {
      out.push(...exitPhaseMarkers);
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

  const exitHeaderSummary = isMulti
    ? `${runs.filter((r) => (r.exit_phases?.length ?? 0) > 0).length}/${runs.length} runs with MuZero phases`
    : formatExitHeaderSummary(primary);

  const primaryExit = primary.summary.exit;
  const primaryExitCfg = getExitCfg(primary);
  const primaryExitLatest = primaryExit?.latest ?? {};
  const primaryExitMaxPhases =
    typeof primaryExitCfg?.max_phases === 'number' && primaryExitCfg.max_phases > 0
      ? primaryExitCfg.max_phases
      : null;

  const exitH2hSeries: MultiSeriesSpec[] = !hasExitPhases
    ? []
    : isMulti
      ? buildExitSeries('exit/h2h_win_rate', {
          scale: 100,
          format: (v) => `${v.toFixed(1)}%`,
        })
      : [
          ...buildExitSeries('exit/h2h_win_rate', {
            axis: 'left',
            scale: 100,
            suffix: 'H2H WR',
            format: (v) => `${v.toFixed(1)}%`,
          }),
          {
            ...buildExitSeries('exit/search_kept_mean_q_gain', {
              fallbackKey: 'exit/search_mean_q_gain',
              axis: 'right',
              suffix: 'Q-gain',
              format: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(4)}`,
            })[0],
            color: '#D8DCE3',
          },
        ];

  const exitRefineSeries: MultiSeriesSpec[] = !hasExitPhases
    ? []
    : isMulti
      ? buildExitSeries('exit/refine_kl_anchor_end', {
          format: (v) => v.toFixed(4),
        })
      : [
          ...buildExitSeries('exit/refine_kl_anchor_end', {
            axis: 'left',
            suffix: 'KL anchor',
            format: (v) => v.toFixed(4),
          }),
          {
            ...buildExitSeries('exit/keep_rate', {
              axis: 'right',
              scale: 100,
              suffix: 'kept %',
              format: (v) => `${v.toFixed(1)}%`,
            })[0],
            color: '#D8DCE3',
          },
        ];

  const allExitTableRows = (() => {
    const list: Array<{ run: RunCompareEntry; runIdx: number; phase: Record<string, number | undefined> }> = [];
    runs.forEach((r, idx) => {
      for (const p of r.exit_phases ?? []) {
        list.push({ run: r, runIdx: idx, phase: p });
      }
    });
    // Most recent rounds first for fast scanning on phone
    return list.sort((a, b) => {
      const sa = Number(a.phase['exit/step'] ?? a.phase.timesteps ?? 0);
      const sb = Number(b.phase['exit/step'] ?? b.phase.timesteps ?? 0);
      if (sb !== sa) return sb - sa;
      return Number(b.phase['exit/round'] ?? 0) - Number(a.phase['exit/round'] ?? 0);
    });
  })();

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

      {/* Single-Run Hero + 2x2 Vitals Strip (5-col on desktop) OR Multi-Run Comparison */}
      {!isMulti ? (() => {
        const ppoCfg = (primary.config as Record<string, unknown> | undefined)?.ppo as
          | Record<string, unknown>
          | undefined;
        const minSteadyFloor =
          typeof ppoCfg?.min_steady_sps === 'number' && ppoCfg.min_steady_sps > 0
            ? ppoCfg.min_steady_sps
            : null;
        const curSps = primary.summary.steady_sps ?? primary.summary.latest['perf/overall_sps'];
        const floorDelta =
          minSteadyFloor != null && curSps != null ? curSps - minSteadyFloor : null;
        const floorClass =
          floorDelta == null
            ? 'dim-text'
            : floorDelta < 0
              ? 'polarity-neg'
              : floorDelta < minSteadyFloor! * 0.1
                ? 'accent-text'
                : 'polarity-pos';

        const primaryLeague = leagueCompare?.runs[primary.run_id];
        let hardestOpp: { id: string; kind: string; wr: number } | null = null;
        for (const e of primaryLeague?.entries ?? []) {
          if (e.status === 'untested' || e.ema_winrate == null) continue;
          if (!hardestOpp || e.ema_winrate < hardestOpp.wr) {
            hardestOpp = { id: e.entry_id, kind: e.kind, wr: e.ema_winrate };
          }
        }

        const runUnread = (primary.alert_markers ?? []).filter((m) => !m.acknowledged).length;
        const effAlerts = runUnread > 0 ? runUnread : unreadAlerts;
        const gpuUtil = primaryHw['hw/gpu_util_pct'];
        const gpuTemp = primaryHw['hw/gpu_temp_c'];
        const hasGpuQuick = typeof gpuUtil === 'number' || typeof gpuTemp === 'number';

        return (
        <div className="summary-strip">
          <div className="kpi-card hero">
            <div className="kpi-label">
              <span>{primary.summary.progress_basis === 'wall' ? 'Wall / Steps' : 'Timesteps'}</span>
              <span className="hero-status-group">
                {primary.summary.heartbeat_age_s != null && (
                  <span className="dim-text tabular hero-hb">
                    {formatAge(primary.summary.heartbeat_age_s)}
                  </span>
                )}
                <span className={`status-chip ${primary.summary.effective_status}`}>
                  {primary.summary.effective_status}
                </span>
              </span>
            </div>
            <div className="kpi-hero-row">
              <div className="kpi-value">{formatSteps(primary.summary.timesteps)}</div>
              {primary.summary.eta_seconds && primary.summary.eta_seconds > 0 ? (
                <span className="kpi-eta-badge mono">
                  ETA {formatDuration(primary.summary.eta_seconds)}
                </span>
              ) : null}
            </div>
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
                      ? `Wall ${formatDuration(primary.summary.wall_s)}`
                      : formatAge(primary.summary.heartbeat_age_s)}
                  </span>
                </div>
              </>
            ) : (
              <div className="kpi-meta">
                <span>Iter {formatInteger(primary.summary.iteration)}</span>
                <span>Wall {formatDuration(primary.summary.wall_s)}</span>
              </div>
            )}
          </div>

          <div className="kpi-card">
            <div className="kpi-label">
              <span>Throughput</span>
              {floorDelta != null && (
                <span className={`mono ${floorClass}`} style={{ fontSize: '10px', textTransform: 'none' }}>
                  {floorDelta >= 0 ? '+' : ''}
                  {formatSteps(Math.abs(floorDelta))}
                </span>
              )}
            </div>
            <div className="kpi-value">
              {formatInteger(curSps)} <span className="kpi-unit">SPS</span>
            </div>
            <div className="kpi-meta">
              {minSteadyFloor != null ? (
                <span>Floor {formatSteps(minSteadyFloor)}</span>
              ) : (
                <span>Col {formatSteps(primary.summary.latest['perf/collect_sps'])}</span>
              )}
              <span>
                {minSteadyFloor != null
                  ? `Col ${formatSteps(primary.summary.latest['perf/collect_sps'])}`
                  : `Lrn ${formatSteps(primary.summary.latest['perf/consume_sps'])}`}
              </span>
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
            <div className="kpi-label">
              <span>Zoo Winrate</span>
              <span className="dim-text mono" style={{ fontSize: '10px', textTransform: 'none' }}>
                P{formatInteger(primary.summary.latest['league/zoo_size'])}
              </span>
            </div>
            <div className="kpi-value">
              {formatPct(primary.summary.latest['league/main_winrate_vs_zoo'], 1, true)}
            </div>
            <div className="kpi-meta">
              {hardestOpp ? (
                <span className="truncate-inline" title={`Hardest: ${hardestOpp.id}`}>
                  Min{' '}
                  {shortOpponentName(hardestOpp.id, {
                    kind: hardestOpp.kind,
                    currentRunId: primary.run_id,
                    currentDisplayName: primary.display_name,
                  })}{' '}
                  {formatPct(hardestOpp.wr, 0, true)}
                </span>
              ) : (
                <>
                  <span>Pool {formatInteger(primary.summary.latest['league/zoo_size'])}</span>
                  <span>
                    {formatInteger(primary.summary.latest['league/zoo_goals_for'])}–
                    {formatInteger(primary.summary.latest['league/zoo_goals_against'])}
                  </span>
                </>
              )}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">
              <span>Entropy / KL</span>
              {effAlerts > 0 && onOpenAlerts ? (
                <button
                  type="button"
                  className="alert-count-chip"
                  onClick={onOpenAlerts}
                  style={{ border: 'none', cursor: 'pointer' }}
                  title={`${effAlerts} unread alerts`}
                >
                  {effAlerts}
                </button>
              ) : hasGpuQuick ? (
                <span className="dim-text mono" style={{ fontSize: '10px', textTransform: 'none' }}>
                  {typeof gpuUtil === 'number' ? `${Math.round(gpuUtil)}%` : ''}
                  {typeof gpuTemp === 'number' ? ` ${Math.round(gpuTemp)}°` : ''}
                </span>
              ) : null}
            </div>
            <div className="kpi-value">
              {formatFixed(primary.summary.latest['ppo/entropy'], 2)}{' '}
              <span className="muted-text" style={{ fontSize: '14px', fontWeight: 500 }}>
                / {formatFixed(primary.summary.latest['ppo/approx_kl'], 4)}
              </span>
            </div>
            <div className="kpi-meta">
              <span>Clip {formatPct(primary.summary.latest['ppo/clip_fraction'], 1, true)}</span>
              <span>EntC {formatFixed(primary.summary.latest['ppo/ent_coef'], 4)}</span>
            </div>
          </div>
        </div>
        );
      })() : (
        <>
          <div className="table-card desktop-only-table">
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Status</th>
                    <th className="num">{effectiveChain ? 'Total Steps' : 'Steps'}</th>
                    <th className="num">{effectiveChain && xMode === 'wall' ? 'Total Wall' : 'Wall'}</th>
                    <th className="num">Steady SPS</th>
                    <th className="num">Value EV</th>
                    <th className="num">Zoo WR</th>
                    <th className="num">Entropy</th>
                    <th className="num">Approx KL</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r, idx) => {
                    const stepOff = lineageStepOffsets.get(r.run_id) ?? 0;
                    const wallOff = lineageWallOffsets.get(r.run_id) ?? 0;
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
                      <td>
                        <span className={`status-chip ${r.summary.effective_status}`}>
                          {r.summary.effective_status}
                        </span>
                      </td>
                      <td
                        className="num"
                        title={
                          stepOff > 0
                            ? `Total ${formatSteps(r.summary.timesteps + stepOff)} (Base ${formatSteps(stepOff)} + Run ${formatSteps(r.summary.timesteps)})`
                            : undefined
                        }
                      >
                        {effectiveChain && stepOff > 0 ? (
                          <>
                            {formatSteps(r.summary.timesteps + stepOff)}{' '}
                            <span className="dim-text">(+{formatSteps(r.summary.timesteps)})</span>
                          </>
                        ) : (
                          formatSteps(r.summary.timesteps)
                        )}
                      </td>
                      <td className="num muted-text">
                        {effectiveChain && xMode === 'wall' && wallOff > 0 ? (
                          <>
                            {formatDuration(r.summary.wall_s + wallOff)}{' '}
                            <span className="dim-text">(+{formatDuration(r.summary.wall_s)})</span>
                          </>
                        ) : (
                          formatDuration(r.summary.wall_s)
                        )}
                      </td>
                      <td className="num">{formatInteger(r.summary.steady_sps)}</td>
                      <td className="num">{formatFixed(r.summary.latest['ppo/ev_sparse'], 3)}</td>
                      <td className="num">
                        {formatPct(r.summary.latest['league/main_winrate_vs_zoo'], 1, true)}
                      </td>
                      <td className="num">{formatFixed(r.summary.latest['ppo/entropy'], 2)}</td>
                      <td className="num">{formatFixed(r.summary.latest['ppo/approx_kl'], 4)}</td>
                    </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Mobile Stacked Per-Metric Delta Scorecards (<= 680px, zero horizontal scroll) */}
          <div className="mobile-delta-cards">
            {(() => {
              const base = runs[0];
              const diffCount = (compareData?.config_diff ?? []).length;
              const fmtSigned = (delta: number, dec = 3, suffix = '') =>
                `${delta > 0 ? '+' : ''}${delta.toFixed(dec)}${suffix}`;

              const metricCards: Array<{
                title: string;
                renderRun: (r: RunCompareEntry, idx: number) => { val: string; delta?: string; deltaClass?: string };
              }> = [
                {
                  title: 'Steps & Steady SPS',
                  renderRun: (r, idx) => {
                    const sps = r.summary.steady_sps;
                    const bSps = base.summary.steady_sps;
                    const d = idx > 0 && sps != null && bSps != null ? sps - bSps : null;
                    return {
                      val: `${formatSteps(r.summary.timesteps)} · ${formatInteger(sps)} SPS`,
                      delta: d != null ? `${d >= 0 ? '+' : '−'}${formatSteps(Math.abs(d))}` : undefined,
                      deltaClass: d == null ? undefined : d >= 0 ? 'polarity-pos' : 'polarity-neg',
                    };
                  },
                },
                {
                  title: 'Value EV & Zoo WR',
                  renderRun: (r, idx) => {
                    const ev = r.summary.latest['ppo/ev_sparse'];
                    const bEv = base.summary.latest['ppo/ev_sparse'];
                    const wr = r.summary.latest['league/main_winrate_vs_zoo'];
                    const dEv = idx > 0 && ev != null && bEv != null ? ev - bEv : null;
                    return {
                      val: `EV ${formatFixed(ev, 3)} · WR ${formatPct(wr, 1, true)}`,
                      delta: dEv != null ? fmtSigned(dEv, 3) : undefined,
                      deltaClass: dEv == null ? undefined : dEv >= 0 ? 'polarity-pos' : 'polarity-neg',
                    };
                  },
                },
                {
                  title: 'Entropy & Approx KL',
                  renderRun: (r, idx) => {
                    const ent = r.summary.latest['ppo/entropy'];
                    const bEnt = base.summary.latest['ppo/entropy'];
                    const kl = r.summary.latest['ppo/approx_kl'];
                    const dEnt = idx > 0 && ent != null && bEnt != null ? ent - bEnt : null;
                    return {
                      val: `Ent ${formatFixed(ent, 2)} · KL ${formatFixed(kl, 4)}`,
                      delta: dEnt != null ? fmtSigned(dEnt, 2) : undefined,
                      deltaClass: 'dim-text',
                    };
                  },
                },
              ];

              return (
                <>
                  {metricCards.map((mc) => (
                    <div key={mc.title} className="delta-card">
                      <div className="delta-card-title">{mc.title}</div>
                      {runs.map((r, idx) => {
                        const res = mc.renderRun(r, idx);
                        return (
                          <div key={r.run_id} className="delta-row">
                            <div className="delta-run-label">
                              <span
                                className="run-pill-swatch"
                                style={{ backgroundColor: RUN_PALETTE[idx % RUN_PALETTE.length] }}
                              />
                              <span className="mono delta-run-name">{shortRunNames[idx]}</span>
                            </div>
                            <div className="delta-val-group tabular">
                              <span className="mono">{res.val}</span>
                              {res.delta && (
                                <span className={`mono ${res.deltaClass ?? 'dim-text'}`}>
                                  {res.delta}
                                </span>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  ))}
                  {diffCount > 0 && (
                    <button
                      type="button"
                      className="btn-control"
                      style={{ justifyContent: 'space-between', width: '100%' }}
                      onClick={() =>
                        document
                          .getElementById('config-diff-section')
                          ?.scrollIntoView({ behavior: 'smooth' })
                      }
                    >
                      <span>Config Differences</span>
                      <span className="mono accent-text">{diffCount} differing keys ↓</span>
                    </button>
                  )}
                </>
              );
            })()}
          </div>
        </>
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
          {hasExitPhases && (
            <button
              type="button"
              className={`btn-control ${showExitMarkers ? 'active' : ''}`}
              onClick={() => setShowExitMarkers((prev) => !prev)}
              title="Overlay MuZero (ExIt) refinement rounds on the PPO curves"
            >
              MuZero Markers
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

      {/* Collapsible MuZero (ExIt) Refinement Section */}
      {hasExit && (
        <div className="accordion-card">
          <button
            type="button"
            className="accordion-trigger"
            onClick={() => setExitOpen((prev) => !(prev !== null ? prev : hasExitPhases))}
            aria-expanded={effectiveExitOpen}
          >
            <span>MuZero (ExIt) Refinement</span>
            <span
              className="muted-text mono tabular"
              style={{ display: 'inline-flex', alignItems: 'center', gap: '14px', flexWrap: 'wrap' }}
            >
              {exitHeaderSummary && <span style={{ color: '#D8DCE3' }}>{exitHeaderSummary}</span>}
              <span>{effectiveExitOpen ? '− Collapse' : '+ Expand'}</span>
            </span>
          </button>

          {effectiveExitOpen && (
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
              {!hasExitPhases ? (
                <div className="empty-state" style={{ padding: '20px 16px' }}>
                  MuZero (ExIt) is armed and waiting for its first trigger
                  {typeof primaryExitCfg?.first_trigger_step === 'number'
                    ? ` at ${formatSteps(primaryExitCfg.first_trigger_step)}`
                    : ''}
                  {typeof primaryExitCfg?.num_states === 'number' &&
                  typeof primaryExitCfg?.num_simulations === 'number'
                    ? ` (${formatInteger(primaryExitCfg.num_states)} roots · ${primaryExitCfg.num_simulations} sims · ${primaryExitCfg.num_candidates ?? '?'} candidates)`
                    : ''}
                  . Phase graphs and round metrics will populate automatically once Round 1 finishes.
                </div>
              ) : (
                <>
                  {!isMulti && primaryExit && (
                    <div className="bm-stats-4">
                      <div className="kpi-card">
                        <div className="kpi-label">
                          <span>Accepted Rounds</span>
                          {primaryExitMaxPhases != null && (
                            <span className="dim-text tabular">
                              {primaryExit.rounds}/{primaryExitMaxPhases}
                            </span>
                          )}
                        </div>
                        <div className="kpi-value">
                          {primaryExit.accepted} / {primaryExit.rounds}
                        </div>
                        <div className="progress-track">
                          <div
                            className="progress-fill"
                            style={{
                              width: `${
                                primaryExit.rounds > 0
                                  ? Math.min(100, (100 * primaryExit.accepted) / primaryExit.rounds)
                                  : 0
                              }%`,
                            }}
                          />
                        </div>
                        <div className="kpi-meta">
                          <span>{primaryExit.rolled_back} rolled back</span>
                          <span>
                            {typeof primaryExitLatest['exit/next_trigger_step'] === 'number'
                              ? `Next @ ${formatSteps(primaryExitLatest['exit/next_trigger_step'])}`
                              : ''}
                          </span>
                        </div>
                      </div>

                      <div className="kpi-card">
                        <div className="kpi-label">
                          <span>Latest H2H Gate</span>
                          <span
                            className={`status-chip ${
                              Number(primaryExitLatest['exit/accepted'] ?? 0) >= 0.5
                                ? 'completed'
                                : 'failed'
                            }`}
                          >
                            {Number(primaryExitLatest['exit/accepted'] ?? 0) >= 0.5
                              ? 'accepted'
                              : 'rolled back'}
                          </span>
                        </div>
                        <div className="kpi-value">
                          {typeof primaryExitLatest['exit/h2h_win_rate'] === 'number'
                            ? `${(primaryExitLatest['exit/h2h_win_rate'] * 100).toFixed(1)}%`
                            : '—'}
                        </div>
                        <div className="kpi-meta">
                          <span>
                            {typeof primaryExitLatest['exit/h2h_ci95_lo'] === 'number' &&
                            typeof primaryExitLatest['exit/h2h_ci95_hi'] === 'number'
                              ? `CI ${(primaryExitLatest['exit/h2h_ci95_lo'] * 100).toFixed(0)}–${(
                                  primaryExitLatest['exit/h2h_ci95_hi'] * 100
                                ).toFixed(0)}%`
                              : 'CI —'}
                          </span>
                          <span>
                            {typeof primaryExitLatest['exit/h2h_goals_post'] === 'number' &&
                            typeof primaryExitLatest['exit/h2h_goals_pre'] === 'number'
                              ? `${Math.round(primaryExitLatest['exit/h2h_goals_post'])}–${Math.round(
                                  primaryExitLatest['exit/h2h_goals_pre']
                                )} (${Math.round(primaryExitLatest['exit/h2h_games'] ?? 0)}g)`
                              : ''}
                          </span>
                        </div>
                      </div>

                      <div className="kpi-card">
                        <div className="kpi-label">Search Q-Gain &amp; Roots</div>
                        <div className="kpi-value">
                          {(() => {
                            const qg =
                              primaryExitLatest['exit/search_kept_mean_q_gain'] ??
                              primaryExitLatest['exit/search_mean_q_gain'];
                            return typeof qg === 'number'
                              ? `${qg >= 0 ? '+' : ''}${qg.toFixed(4)}`
                              : '—';
                          })()}
                        </div>
                        <div className="kpi-meta">
                          <span>
                            {typeof primaryExitLatest['exit/roots_kept'] === 'number' &&
                            typeof primaryExitLatest['exit/roots_collected'] === 'number'
                              ? `Kept ${formatInteger(primaryExitLatest['exit/roots_kept'])}/${formatInteger(
                                  primaryExitLatest['exit/roots_collected']
                                )} (${((primaryExitLatest['exit/keep_rate'] ?? 0) * 100).toFixed(0)}%)`
                              : 'Roots —'}
                          </span>
                          <span>
                            {typeof primaryExitLatest['exit/search_roots_per_sec'] === 'number'
                              ? `${primaryExitLatest['exit/search_roots_per_sec'].toFixed(0)} r/s`
                              : ''}
                          </span>
                        </div>
                      </div>

                      <div className="kpi-card">
                        <div className="kpi-label">Refinement KL &amp; Wall</div>
                        <div className="kpi-value">
                          {typeof primaryExitLatest['exit/refine_kl_anchor_end'] === 'number'
                            ? primaryExitLatest['exit/refine_kl_anchor_end'].toFixed(4)
                            : '—'}
                        </div>
                        <div className="kpi-meta">
                          <span>
                            {typeof primaryExitLatest['exit/refine_entropy_pre'] === 'number' &&
                            typeof primaryExitLatest['exit/refine_entropy_post'] === 'number'
                              ? `Ent ${primaryExitLatest['exit/refine_entropy_pre'].toFixed(2)}→${primaryExitLatest[
                                  'exit/refine_entropy_post'
                                ].toFixed(2)}`
                              : 'Ent —'}
                          </span>
                          <span>
                            {typeof primaryExitLatest['exit/time_total_s'] === 'number'
                              ? `Wall ${formatDuration(primaryExitLatest['exit/time_total_s'])}`
                              : ''}
                          </span>
                        </div>
                      </div>
                    </div>
                  )}

                  <div className="charts-grid">
                    <TelemetryChart
                      title={isMulti ? 'MuZero H2H Winrate (%)' : 'MuZero H2H Gate & Q-Gain'}
                      xMode={xMode}
                      emaAlpha={0}
                      zoomXRange={zoomXRange}
                      onZoomXChange={setZoomXRange}
                      leftDomain={[0, 100]}
                      referenceLineLeft={{
                        value:
                          typeof primaryExitCfg?.min_accept_winrate === 'number'
                            ? primaryExitCfg.min_accept_winrate * 100
                            : 50,
                        label:
                          typeof primaryExitCfg?.min_accept_winrate === 'number'
                            ? `Gate ${Math.round(primaryExitCfg.min_accept_winrate * 100)}%`
                            : '50%',
                      }}
                      series={exitH2hSeries}
                      markers={markersForChart('exit_h2h')}
                      highlighted={chartMatchesMetric('exit_h2h', focusedAlert?.metric_key)}
                      showPoints={true}
                    />

                    <TelemetryChart
                      title={isMulti ? 'Refinement KL to Anchor' : 'Refinement KL & Keep Rate'}
                      xMode={xMode}
                      emaAlpha={0}
                      zoomXRange={zoomXRange}
                      onZoomXChange={setZoomXRange}
                      rightDomain={!isMulti ? [0, 100] : undefined}
                      referenceLineLeft={
                        !isMulti && typeof primaryExitCfg?.max_kl_from_pre === 'number'
                          ? {
                              value: primaryExitCfg.max_kl_from_pre,
                              label: `KL Cap ${primaryExitCfg.max_kl_from_pre}`,
                            }
                          : undefined
                      }
                      series={exitRefineSeries}
                      markers={markersForChart('exit_refine')}
                      highlighted={chartMatchesMetric('exit_refine', focusedAlert?.metric_key)}
                      showPoints={true}
                    />
                  </div>

                  <div className="table-card">
                    <div className="table-card-head">
                      <span className="section-label">MuZero (ExIt) Rounds</span>
                      <span className="dim-text tabular">
                        {allExitTableRows.length} phase{allExitTableRows.length === 1 ? '' : 's'}
                      </span>
                    </div>
                    <div className="table-scroll">
                      <table className="data-table">
                        <thead>
                          <tr>
                            {isMulti && <th>Run</th>}
                            <th>Round</th>
                            <th className="num">Step</th>
                            <th>Outcome</th>
                            <th className="num">H2H WR (95% CI)</th>
                            <th className="num">Goals (Open)</th>
                            <th className="num">Q-Gain</th>
                            <th className="num">Roots Kept</th>
                            <th className="num">KL Anchor</th>
                            <th className="num">Ent (Pre→Post)</th>
                            <th className="num">dV Rewind</th>
                            <th className="num">Wall (C/S/R/E)</th>
                          </tr>
                        </thead>
                        <tbody>
                          {allExitTableRows.map(({ run, runIdx, phase }) => {
                            const acc = Number(phase['exit/accepted'] ?? 0) >= 0.5;
                            const rd = phase['exit/round'];
                            const wr = phase['exit/h2h_win_rate'];
                            const ciLo = phase['exit/h2h_ci95_lo'];
                            const ciHi = phase['exit/h2h_ci95_hi'];
                            const gPost = phase['exit/h2h_goals_post'];
                            const gPre = phase['exit/h2h_goals_pre'];
                            const oPost = phase['exit/h2h_open_goals_post'];
                            const oPre = phase['exit/h2h_open_goals_pre'];
                            const qg =
                              phase['exit/search_kept_mean_q_gain'] ??
                              phase['exit/search_mean_q_gain'];
                            const kept = phase['exit/roots_kept'];
                            const col = phase['exit/roots_collected'];
                            const kr = phase['exit/keep_rate'];
                            const kl = phase['exit/refine_kl_anchor_end'];
                            const ePre = phase['exit/refine_entropy_pre'];
                            const ePost = phase['exit/refine_entropy_post'];
                            const dvRew = phase['exit/dv_rewound_frac'];
                            const tTot = phase['exit/time_total_s'];
                            const tC = phase['exit/time_collect_s'];
                            const tS = phase['exit/time_search_s'];
                            const tR = phase['exit/time_refine_s'];
                            const tE = phase['exit/time_eval_s'];

                            return (
                              <tr key={`${run.run_id}:${phase.iteration}:${rd ?? 0}`}>
                                {isMulti && (
                                  <td>
                                    <span
                                      className="run-pill-swatch"
                                      style={{
                                        display: 'inline-block',
                                        marginRight: '8px',
                                        backgroundColor: RUN_PALETTE[runIdx % RUN_PALETTE.length],
                                      }}
                                    />
                                    <span className="mono">{shortRunNames[runIdx]}</span>
                                  </td>
                                )}
                                <td className="mono">
                                  R{typeof rd === 'number' ? Math.round(rd) : '—'}
                                </td>
                                <td className="num">
                                  {formatSteps(phase['exit/step'] ?? phase.timesteps)}
                                </td>
                                <td>
                                  <span className={`status-chip ${acc ? 'completed' : 'failed'}`}>
                                    {acc ? 'accepted' : 'rolled back'}
                                  </span>
                                </td>
                                <td className="num">
                                  {typeof wr === 'number' ? (
                                    <>
                                      <span style={{ color: wr >= 0.5 ? '#34D399' : '#EAECEF' }}>
                                        {(wr * 100).toFixed(1)}%
                                      </span>
                                      {typeof ciLo === 'number' && typeof ciHi === 'number' && (
                                        <span className="dim-text">
                                          {' '}
                                          ({(ciLo * 100).toFixed(0)}–{(ciHi * 100).toFixed(0)})
                                        </span>
                                      )}
                                    </>
                                  ) : (
                                    '—'
                                  )}
                                </td>
                                <td className="num">
                                  {typeof gPost === 'number' && typeof gPre === 'number' ? (
                                    <>
                                      {Math.round(gPost)}–{Math.round(gPre)}
                                      {typeof oPost === 'number' && typeof oPre === 'number' && (
                                        <span className="dim-text">
                                          {' '}
                                          ({Math.round(oPost)}–{Math.round(oPre)})
                                        </span>
                                      )}
                                    </>
                                  ) : (
                                    '—'
                                  )}
                                </td>
                                <td className="num">
                                  {typeof qg === 'number' ? (
                                    <span className={qg > 0 ? 'polarity-pos' : ''}>
                                      {qg >= 0 ? '+' : ''}
                                      {qg.toFixed(4)}
                                    </span>
                                  ) : (
                                    '—'
                                  )}
                                </td>
                                <td className="num">
                                  {typeof kept === 'number' && typeof col === 'number'
                                    ? `${formatInteger(kept)}/${formatInteger(col)} (${(
                                        (kr ?? (col > 0 ? kept / col : 0)) * 100
                                      ).toFixed(0)}%)`
                                    : '—'}
                                </td>
                                <td className="num">
                                  {typeof kl === 'number' ? kl.toFixed(4) : '—'}
                                </td>
                                <td className="num muted-text">
                                  {typeof ePre === 'number' && typeof ePost === 'number'
                                    ? `${ePre.toFixed(2)}→${ePost.toFixed(2)}`
                                    : '—'}
                                </td>
                                <td className="num muted-text">
                                  {typeof dvRew === 'number'
                                    ? `${(dvRew * 100).toFixed(0)}%`
                                    : '—'}
                                </td>
                                <td className="num muted-text">
                                  {typeof tTot === 'number' ? (
                                    <>
                                      <span style={{ color: '#D8DCE3' }}>
                                        {formatDuration(tTot)}
                                      </span>
                                      {typeof tC === 'number' &&
                                        typeof tS === 'number' &&
                                        typeof tR === 'number' &&
                                        typeof tE === 'number' && (
                                          <span className="dim-text">
                                            {' '}
                                            ({Math.round(tC)}/{Math.round(tS)}/{Math.round(tR)}/
                                            {Math.round(tE)}s)
                                          </span>
                                        )}
                                    </>
                                  ) : (
                                    '—'
                                  )}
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
            </div>
          )}
        </div>
      )}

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
        <div id="config-diff-section" className="table-card">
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
