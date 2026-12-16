export function formatSteps(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(val)) return '—';
  const abs = Math.abs(val);
  if (abs >= 1e9) return `${(val / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${(val / 1e6).toFixed(1)}M`;
  if (abs >= 1e3) return `${(val / 1e3).toFixed(1)}K`;
  return `${Math.round(val)}`;
}

export function formatInteger(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(val)) return '—';
  return Math.round(val).toLocaleString('en-US');
}

export function formatFixed(val: number | null | undefined, digits = 2): string {
  if (val == null || !Number.isFinite(val)) return '—';
  return val.toFixed(digits);
}

export function formatPct(val: number | null | undefined, digits = 1, isUnitRatio = true): string {
  if (val == null || !Number.isFinite(val)) return '—';
  const pct = isUnitRatio ? val * 100 : val;
  return `${pct.toFixed(digits)}%`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '—';
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const remS = s % 60;
  if (m < 60) return `${m}m ${remS.toString().padStart(2, '0')}s`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  if (h < 24) return `${h}h ${remM.toString().padStart(2, '0')}m`;
  const d = Math.floor(h / 24);
  const remH = h % 24;
  return `${d}d ${remH}h`;
}

export function formatAge(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return '—';
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h ago`;
  return `${Math.floor(h / 24)}d ago`;
}

export function formatSyncClock(iso: string | null | undefined): string {
  if (!iso) return '—';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return '—';
  return dt.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  });
}

export interface ShortOpponentOptions {
  kind?: string;
  currentRunId?: string | null;
  currentDisplayName?: string | null;
}

export function shortOpponentName(
  entryId: string,
  opts?: ShortOpponentOptions
): string {
  // Compact long entry IDs like "historical_agudo2-gen2-phase2-750m_s660480000_f1ad594cde"
  const isHistorical =
    opts?.kind === 'historical' || /^historical_/i.test(entryId);
  const clean = entryId
    .replace(/^(historical|seed|external)_/, '')
    .replace(/^agudo2-/, '')
    .replace(/_[0-9a-f]{8,12}$/i, '');

  const normRun = (s: string | null | undefined) =>
    (s ?? '').trim().replace(/^agudo2-/, '').toLowerCase();

  const matchesCurrentRun = (prefix: string): boolean => {
    if (!isHistorical) return false;
    const p = normRun(prefix);
    if (!p) return false;
    const rId = normRun(opts?.currentRunId);
    const dName = normRun(opts?.currentDisplayName);
    return (Boolean(rId) && p === rId) || (Boolean(dName) && p === dName);
  };

  const m = clean.match(/^(.+)_s(\d+)$/);
  if (m) {
    const steps = Number(m[2]);
    const stepStr = steps >= 1000 ? formatSteps(steps) : m[2];
    const prefix = matchesCurrentRun(m[1]) ? 'self' : m[1];
    return `${prefix}@${stepStr}`;
  }

  const atIdx = clean.lastIndexOf('@');
  if (atIdx > 0) {
    const base = clean.slice(0, atIdx);
    const suffix = clean.slice(atIdx + 1);
    if (matchesCurrentRun(base)) {
      return `self@${suffix}`;
    }
  }
  return clean;
}

export function computeEma(values: Array<number | null>, alpha: number): Array<number | null> {
  if (alpha <= 0 || alpha >= 1) return values;
  const out: Array<number | null> = new Array(values.length).fill(null);
  let prev: number | null = null;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v == null || !Number.isFinite(v)) {
      out[i] = prev;
      continue;
    }
    prev = prev == null ? v : alpha * v + (1 - alpha) * prev;
    out[i] = prev;
  }
  return out;
}

export const RUN_PALETTE = ['#F59E2D', '#D8DCE3', '#4EA8DE', '#C084FC'];
