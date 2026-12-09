import React, { useEffect, useRef, useState } from 'react';
import { api } from '../api';
import { formatDuration, formatSteps, formatSyncClock } from '../format';
import type { AlertEvent, AlertRule, RunListItem } from '../types';

interface AlertsDrawerProps {
  open: boolean;
  events: AlertEvent[];
  rules: AlertRule[];
  runs: RunListItem[];
  onClose: () => void;
  onJumpToAlert: (ev: AlertEvent) => void;
  onRefreshAlerts: () => void;
}

const COMMON_METRICS = [
  'run/status',
  'run/eta_seconds',
  'ppo/ev_sparse',
  'ppo/entropy',
  'ppo/approx_kl',
  'perf/overall_sps',
  'league/main_winrate_vs_zoo',
  'ppo/goals_per_min',
  'ppo/clip_fraction',
  'hw/gpu_temp_c',
  'hw/gpu_power_w',
  'hw/gpu_clock_mhz',
  'hw/gpu_util_pct',
  'hw/cpu_util_pct',
  'exit/h2h_win_rate',
  'exit/search_mean_q_gain',
  'exit/refine_kl_anchor_end',
  'exit/keep_rate',
  'exit/ppo_aux_kl_loss',
];

export const AlertsDrawer: React.FC<AlertsDrawerProps> = ({
  open,
  events,
  rules,
  runs,
  onClose,
  onJumpToAlert,
  onRefreshAlerts,
}) => {
  const formRef = useRef<HTMLFormElement | null>(null);
  const [panelTab, setPanelTab] = useState<'events' | 'rules'>('events');
  const [editingRuleId, setEditingRuleId] = useState<number | null>(null);
  const [name, setName] = useState('');
  const [metricKey, setMetricKey] = useState('ppo/ev_sparse');
  const [condType, setCondType] = useState<AlertRule['condition_type']>('gt');
  const [threshold, setThreshold] = useState('0.9');
  const [windowSec, setWindowSec] = useState('300');
  const [minElapsed, setMinElapsed] = useState('120');
  const [minSteps, setMinSteps] = useState('0');
  const [consecHits, setConsecHits] = useState('2');
  const [cooldownSec, setCooldownSec] = useState('300');
  const [scopeType, setScopeType] = useState<'all' | 'group' | 'run'>('all');
  const [scopeValue, setScopeValue] = useState('');
  const [webhookUrl, setWebhookUrl] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [whStatus, setWhStatus] = useState<string | null>(null);
  const [formErr, setFormErr] = useState<string | null>(null);

  const resetForm = () => {
    setEditingRuleId(null);
    setName('');
    setMetricKey('ppo/ev_sparse');
    setCondType('gt');
    setThreshold('0.9');
    setWindowSec('300');
    setMinElapsed('120');
    setMinSteps('0');
    setConsecHits('2');
    setCooldownSec('300');
    setScopeType('all');
    setScopeValue('');
    setWebhookUrl('');
    setWhStatus(null);
    setFormErr(null);
  };

  const startEditRule = (rule: AlertRule) => {
    setEditingRuleId(rule.id);
    setName(rule.name);
    setMetricKey(rule.metric_key);
    setCondType(rule.condition_type);
    setThreshold(String(rule.threshold));
    setWindowSec(String(rule.window_seconds));
    setMinElapsed(String(rule.min_elapsed_seconds));
    setMinSteps(String(rule.min_steps));
    setConsecHits(String(rule.consecutive_hits));
    setCooldownSec(String(rule.cooldown_seconds));
    setScopeType(rule.scope_type);
    setScopeValue(rule.scope_value || '');
    setWebhookUrl(rule.webhook_url || '');
    setWhStatus(null);
    setFormErr(null);
    requestAnimationFrame(() => {
      formRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  };

  useEffect(() => {
    if (!open) {
      resetForm();
    }
  }, [open]);

  if (!open) return null;

  const isStateChange = condType === 'state_change';
  const isRate = condType === 'rate_gt' || condType === 'rate_lt' || condType === 'abs_rate_gt';

  const handleSaveRule = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormErr(null);
    const numThresh = isStateChange ? 0 : Number(threshold);
    const effMetricKey = isStateChange ? metricKey.trim() || 'run/status' : metricKey.trim();
    if (!name.trim() || !effMetricKey || !Number.isFinite(numThresh)) {
      setFormErr('Name, metric key, and numeric threshold are required.');
      return;
    }
    const numOr = (raw: string, fallback: number) => {
      const n = Number(raw);
      return raw.trim() !== '' && Number.isFinite(n) ? n : fallback;
    };
    const payload: Partial<AlertRule> = {
      name: name.trim(),
      metric_key: effMetricKey,
      condition_type: condType,
      threshold: numThresh,
      window_seconds: isStateChange ? 300 : numOr(windowSec, 300),
      min_elapsed_seconds: isStateChange ? 0 : numOr(minElapsed, 0),
      min_steps: isStateChange ? 0 : numOr(minSteps, 0),
      consecutive_hits: isStateChange ? 1 : Math.max(1, Math.round(numOr(consecHits, 1))),
      cooldown_seconds: isStateChange ? 0 : numOr(cooldownSec, 300),
      scope_type: scopeType,
      scope_value: scopeType === 'all' ? '' : scopeValue.trim(),
      webhook_url: webhookUrl.trim(),
    };
    setSubmitting(true);
    try {
      if (editingRuleId !== null) {
        await api.updateAlertRule(editingRuleId, payload);
        resetForm();
      } else {
        await api.createAlertRule({ ...payload, enabled: true });
        setName('');
      }
      onRefreshAlerts();
    } catch (err) {
      setFormErr(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleToggleRule = async (rule: AlertRule) => {
    await api.updateAlertRule(rule.id, { enabled: !rule.enabled });
    onRefreshAlerts();
  };

  const handleDeleteRule = async (ruleId: number) => {
    await api.deleteAlertRule(ruleId);
    if (editingRuleId === ruleId) {
      resetForm();
    }
    onRefreshAlerts();
  };

  const handleAck = async (evId: number) => {
    await api.ackAlertEvent(evId);
    onRefreshAlerts();
  };

  const handleAckAll = async () => {
    await api.ackAllAlerts();
    onRefreshAlerts();
  };

  const handleTestWebhook = async () => {
    setWhStatus('Sending test…');
    try {
      const res = await api.testWebhook(webhookUrl.trim());
      setWhStatus(res.ok ? `Delivered (${res.status_code})` : `Failed: ${res.error || res.status_code}`);
    } catch (err) {
      setWhStatus(`Failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const groups = Array.from(new Set(runs.map((r) => r.experiment_group).filter(Boolean))).sort();

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div
        className="drawer-panel wide"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label="Alerts"
      >
        <div className="drawer-header">
          <div className="segmented">
            <button
              type="button"
              className={`seg-btn ${panelTab === 'events' ? 'active' : ''}`}
              onClick={() => setPanelTab('events')}
            >
              Alerts ({events.filter((e) => !e.acknowledged).length})
            </button>
            <button
              type="button"
              className={`seg-btn ${panelTab === 'rules' ? 'active' : ''}`}
              onClick={() => setPanelTab('rules')}
            >
              Rules ({rules.length})
            </button>
          </div>
          <div className="toolbar-group">
            {panelTab === 'events' && events.some((e) => !e.acknowledged) && (
              <button type="button" className="btn-control" onClick={handleAckAll}>
                Ack All
              </button>
            )}
            <button type="button" className="btn-control" onClick={onClose}>
              Close
            </button>
          </div>
        </div>

        <div className="drawer-body">
          {panelTab === 'events' ? (
            events.length === 0 ? (
              <div className="empty-state">
                No alerts triggered yet. Create value or per-minute rate rules in the Rules tab.
              </div>
            ) : (
              events.map((ev) => (
                <div key={ev.id} className={`alert-item ${ev.acknowledged ? '' : 'unread'}`}>
                  <div className="section-toolbar">
                    <span className="mono" style={{ fontWeight: 600, color: '#EAECEF' }}>
                      {ev.rule_name}
                    </span>
                    <span className="dim-text tabular" style={{ fontSize: '11px' }}>
                      {formatSyncClock(ev.triggered_at)}
                    </span>
                  </div>
                  <div style={{ fontSize: '12px', color: '#D8DCE3' }}>{ev.message}</div>
                  <div className="section-toolbar">
                    <span className="dim-text mono" style={{ fontSize: '11px' }}>
                      {ev.run_display_name || ev.run_id} · {formatSteps(ev.timesteps)} ·{' '}
                      {formatDuration(ev.wall_s)}
                    </span>
                    <div className="toolbar-group">
                      <button
                        type="button"
                        className="btn-control"
                        onClick={() => {
                          onJumpToAlert(ev);
                          onClose();
                        }}
                      >
                        Inspect Chart
                      </button>
                      {!ev.acknowledged && (
                        <button
                          type="button"
                          className="btn-control"
                          onClick={() => handleAck(ev.id)}
                        >
                          Ack
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              ))
            )
          ) : (
            <>
              <form
                ref={formRef}
                onSubmit={handleSaveRule}
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '10px',
                  padding: '12px',
                  background: '#08090B',
                  border: `1px solid ${editingRuleId !== null ? '#B86A14' : '#232730'}`,
                  borderRadius: '4px',
                }}
              >
                <div className="section-toolbar">
                  <div className="section-label">
                    {editingRuleId !== null ? `Edit Alert Rule #${editingRuleId}` : 'New Alert Rule'}
                  </div>
                  {editingRuleId !== null && (
                    <button type="button" className="btn-control" onClick={resetForm}>
                      Cancel
                    </button>
                  )}
                </div>

                <div className="form-row-2">
                  <div className="form-field">
                    <label className="form-label" htmlFor="rule-name">Rule Name</label>
                    <input
                      id="rule-name"
                      className="input-control"
                      placeholder="High EV milestone"
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                    />
                  </div>
                  <div className="form-field">
                    <label className="form-label" htmlFor="rule-metric">Metric Key</label>
                    <input
                      id="rule-metric"
                      list="agudo-metric-keys"
                      className="input-control mono"
                      value={metricKey}
                      onChange={(e) => setMetricKey(e.target.value)}
                    />
                    <datalist id="agudo-metric-keys">
                      {COMMON_METRICS.map((m) => (
                        <option key={m} value={m} />
                      ))}
                    </datalist>
                  </div>
                </div>

                <div className={isStateChange ? 'form-row-2' : 'form-row-3'}>
                  <div className="form-field">
                    <label className="form-label" htmlFor="rule-cond">Condition</label>
                    <select
                      id="rule-cond"
                      className="input-control"
                      value={condType}
                      onChange={(e) => {
                        const next = e.target.value as AlertRule['condition_type'];
                        setCondType(next);
                        if (next === 'state_change') {
                          setMetricKey('run/status');
                        }
                      }}
                    >
                      <option value="gt">Value &gt;</option>
                      <option value="lt">Value &lt;</option>
                      <option value="rate_gt">Δ/min &gt;</option>
                      <option value="rate_lt">Δ/min &lt;</option>
                      <option value="abs_rate_gt">|Δ/min| &gt;</option>
                      <option value="state_change">State Change</option>
                    </select>
                  </div>
                  {isStateChange ? (
                    <div className="form-field" style={{ justifyContent: 'flex-end' }}>
                      <div className="dim-text" style={{ fontSize: '11px', paddingBottom: '6px' }}>
                        Fires on any transition (running / stale / completed / stopped / failed)
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="form-field">
                        <label className="form-label" htmlFor="rule-thresh">
                          Threshold {isRate ? '(per min)' : metricKey === 'run/eta_seconds' ? '(sec)' : ''}
                        </label>
                        <input
                          id="rule-thresh"
                          type="number"
                          step="any"
                          className="input-control mono"
                          value={threshold}
                          onChange={(e) => setThreshold(e.target.value)}
                        />
                      </div>
                      <div className="form-field">
                        <label className="form-label" htmlFor="rule-min-wall">Grace (s)</label>
                        <input
                          id="rule-min-wall"
                          type="number"
                          min={0}
                          className="input-control mono"
                          value={minElapsed}
                          onChange={(e) => setMinElapsed(e.target.value)}
                        />
                      </div>
                    </>
                  )}
                </div>

                {!isStateChange && (
                  <div className="form-row-3">
                    {isRate ? (
                      <div className="form-field">
                        <label className="form-label" htmlFor="rule-win">Rate Window (s)</label>
                        <input
                          id="rule-win"
                          type="number"
                          min={15}
                          className="input-control mono"
                          value={windowSec}
                          onChange={(e) => setWindowSec(e.target.value)}
                        />
                      </div>
                    ) : (
                      <div className="form-field">
                        <label className="form-label" htmlFor="rule-min-steps">Min Steps</label>
                        <input
                          id="rule-min-steps"
                          type="number"
                          min={0}
                          className="input-control mono"
                          value={minSteps}
                          onChange={(e) => setMinSteps(e.target.value)}
                        />
                      </div>
                    )}
                    <div className="form-field">
                      <label className="form-label" htmlFor="rule-hits">Consecutive Hits</label>
                      <input
                        id="rule-hits"
                        type="number"
                        min={1}
                        className="input-control mono"
                        value={consecHits}
                        onChange={(e) => setConsecHits(e.target.value)}
                      />
                    </div>
                    <div className="form-field">
                      <label className="form-label" htmlFor="rule-cd">Cooldown (s)</label>
                      <input
                        id="rule-cd"
                        type="number"
                        min={0}
                        className="input-control mono"
                        value={cooldownSec}
                        onChange={(e) => setCooldownSec(e.target.value)}
                      />
                    </div>
                  </div>
                )}

                <div className="form-row-2">
                  <div className="form-field">
                    <label className="form-label" htmlFor="rule-scope">Scope</label>
                    <select
                      id="rule-scope"
                      className="input-control"
                      value={scopeType}
                      onChange={(e) => setScopeType(e.target.value as 'all' | 'group' | 'run')}
                    >
                      <option value="all">All Active Runs</option>
                      <option value="group">Experiment Group</option>
                      <option value="run">Specific Run</option>
                    </select>
                  </div>
                  {scopeType !== 'all' && (
                    <div className="form-field">
                      <label className="form-label" htmlFor="rule-scope-val">Target</label>
                      <select
                        id="rule-scope-val"
                        className="input-control mono"
                        value={scopeValue}
                        onChange={(e) => setScopeValue(e.target.value)}
                      >
                        <option value="">Select…</option>
                        {scopeType === 'group'
                          ? groups.map((g) => (
                              <option key={g} value={g}>
                                {g}
                              </option>
                            ))
                          : runs.map((r) => (
                              <option key={r.run_id} value={r.run_id}>
                                {r.display_name}
                              </option>
                            ))}
                      </select>
                    </div>
                  )}
                </div>

                <div className="form-field">
                  <label className="form-label" htmlFor="rule-wh">
                    Webhook URL (Optional — overrides global default)
                  </label>
                  <div style={{ display: 'flex', gap: '8px' }}>
                    <input
                      id="rule-wh"
                      className="input-control mono"
                      placeholder="https://discord.com/api/webhooks/... or https://ntfy.sh/..."
                      value={webhookUrl}
                      onChange={(e) => setWebhookUrl(e.target.value)}
                    />
                    <button type="button" className="btn-control" onClick={handleTestWebhook}>
                      Test
                    </button>
                  </div>
                </div>

                {whStatus && <div className="dim-text" style={{ fontSize: '11px' }}>{whStatus}</div>}
                {formErr && <div className="status-bar error">{formErr}</div>}

                <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '8px' }}>
                  {editingRuleId !== null && (
                    <button type="button" className="btn-control" onClick={resetForm}>
                      Cancel
                    </button>
                  )}
                  <button type="submit" className="btn-primary" disabled={submitting}>
                    {submitting
                      ? editingRuleId !== null
                        ? 'Saving…'
                        : 'Adding…'
                      : editingRuleId !== null
                        ? 'Save Changes'
                        : 'Add Rule'}
                  </button>
                </div>
              </form>

              {rules.map((rule) => (
                <div
                  key={rule.id}
                  className={`alert-item ${editingRuleId === rule.id ? 'unread' : ''}`}
                >
                  <div className="section-toolbar">
                    <span className="mono" style={{ fontWeight: 600 }}>
                      {rule.name}
                    </span>
                    <div className="toolbar-group">
                      <button
                        type="button"
                        className={`btn-control ${editingRuleId === rule.id ? 'active' : ''}`}
                        onClick={() =>
                          editingRuleId === rule.id ? resetForm() : startEditRule(rule)
                        }
                      >
                        {editingRuleId === rule.id ? 'Editing' : 'Edit'}
                      </button>
                      <button
                        type="button"
                        className={`btn-control ${rule.enabled ? 'active' : ''}`}
                        onClick={() => handleToggleRule(rule)}
                      >
                        {rule.enabled ? 'Enabled' : 'Paused'}
                      </button>
                      <button
                        type="button"
                        className="btn-danger"
                        onClick={() => handleDeleteRule(rule.id)}
                      >
                        Delete
                      </button>
                    </div>
                  </div>
                  <div className="dim-text mono" style={{ fontSize: '11px' }}>
                    {rule.condition_type === 'state_change' ? (
                      <>
                        {rule.metric_key} · on state change (running / stale / completed / failed) ·
                        scope {rule.scope_type}
                        {rule.scope_value ? `:${rule.scope_value}` : ''}
                      </>
                    ) : (
                      <>
                        {rule.metric_key} {rule.condition_type}{' '}
                        {rule.metric_key === 'run/eta_seconds' && !rule.condition_type.includes('rate')
                          ? `${rule.threshold}s (${formatDuration(rule.threshold)})`
                          : rule.threshold}
                        {rule.condition_type.includes('rate')
                          ? `/min (${rule.window_seconds}s win)`
                          : ''}{' '}
                        · hits {rule.consecutive_hits} · grace {rule.min_elapsed_seconds}s · cd{' '}
                        {rule.cooldown_seconds}s · scope {rule.scope_type}
                        {rule.scope_value ? `:${rule.scope_value}` : ''}
                      </>
                    )}
                  </div>
                </div>
              ))}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
