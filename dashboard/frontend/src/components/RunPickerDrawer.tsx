import React, { useMemo, useState } from 'react';
import { formatAge, formatFixed, formatPct, formatSteps } from '../format';
import type { RunListItem } from '../types';

interface RunPickerDrawerProps {
  open: boolean;
  runs: RunListItem[];
  selectedRunIds: string[];
  includeScratch: boolean;
  scratchHiddenCount: number;
  onToggleScratch: (next: boolean) => void;
  onSelectSingle: (runId: string) => void;
  onToggleMulti: (runId: string) => void;
  onClose: () => void;
}

export const RunPickerDrawer: React.FC<RunPickerDrawerProps> = ({
  open,
  runs,
  selectedRunIds,
  includeScratch,
  scratchHiddenCount,
  onToggleScratch,
  onSelectSingle,
  onToggleMulti,
  onClose,
}) => {
  const [search, setSearch] = useState('');

  const grouped = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = runs.filter((r) => {
      if (!q) return true;
      return (
        r.run_id.toLowerCase().includes(q) ||
        r.display_name.toLowerCase().includes(q) ||
        r.experiment_group.toLowerCase().includes(q)
      );
    });
    const map = new Map<string, RunListItem[]>();
    for (const r of filtered) {
      const grp = r.experiment_group || 'ungrouped';
      const list = map.get(grp) ?? [];
      list.push(r);
      map.set(grp, list);
    }
    return Array.from(map.entries());
  }, [runs, search]);

  if (!open) return null;

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div
        className="drawer-panel wide"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label="Run Picker"
      >
        <div className="drawer-header">
          <div className="section-label">Runs ({runs.length})</div>
          <button type="button" className="btn-control" onClick={onClose}>
            Done
          </button>
        </div>

        <div className="drawer-body">
          <div className="section-toolbar">
            <input
              type="text"
              className="input-control"
              style={{ flex: 1 }}
              placeholder="Search runs or experiment groups..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <label
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '6px',
                fontSize: '12px',
                color: '#8B929E',
                cursor: 'pointer',
                whiteSpace: 'nowrap',
              }}
            >
              <input
                type="checkbox"
                checked={includeScratch}
                onChange={(e) => onToggleScratch(e.target.checked)}
              />
              Show scratch{scratchHiddenCount > 0 ? ` (${scratchHiddenCount})` : ''}
            </label>
          </div>

          <div className="dim-text" style={{ fontSize: '11px' }}>
            Click a run to view it, or check up to 4 runs to overlay charts and diff configs.
          </div>

          {grouped.length === 0 ? (
            <div className="empty-state">No matching runs.</div>
          ) : (
            grouped.map(([groupName, items]) => (
              <div key={groupName} style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <div className="picker-group-label">{groupName}</div>
                {items.map((r) => {
                  const isSel = selectedRunIds.includes(r.run_id);
                  return (
                    <div
                      key={r.run_id}
                      className={`picker-row ${isSel ? 'selected' : ''}`}
                      onClick={() => {
                        onSelectSingle(r.run_id);
                        onClose();
                      }}
                    >
                      <div className="picker-row-main">
                        <label
                          className="picker-check-wrap"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <input
                            type="checkbox"
                            checked={isSel}
                            onChange={() => onToggleMulti(r.run_id)}
                            aria-label={`Compare ${r.display_name}`}
                          />
                        </label>
                        <div className="picker-row-text">
                          <div className="picker-row-head">
                            <span className="mono picker-run-name">
                              {r.display_name}
                            </span>
                            <span className={`status-chip ${r.effective_status}`}>
                              {r.effective_status}
                            </span>
                            {r.unread_alerts > 0 && (
                              <span className="alert-count-chip">{r.unread_alerts}</span>
                            )}
                          </div>
                          <div className="dim-text tabular picker-row-meta">
                            <span>
                              {formatSteps(r.latest_metrics.timesteps)} · EV{' '}
                              {formatFixed(r.latest_metrics.ev_sparse, 3)} · WR{' '}
                              {formatPct(r.latest_metrics.zoo_winrate, 1, true)} ·{' '}
                              {formatAge(r.heartbeat_age_s)}
                            </span>
                            {r.gpu_name && (
                              <span className="mono picker-gpu-inline">
                                {r.gpu_name.replace('NVIDIA ', '')}
                              </span>
                            )}
                          </div>
                        </div>
                      </div>

                      {r.gpu_name && (
                        <span className="dim-text mono picker-gpu-side">
                          {r.gpu_name.replace('NVIDIA ', '')}
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
};
