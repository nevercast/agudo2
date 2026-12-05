import React, { useEffect, useState } from 'react';
import { api } from '../api';
import type { ServerSettings } from '../types';

interface SettingsDrawerProps {
  open: boolean;
  settings: ServerSettings | null;
  onClose: () => void;
  onSaved: (updated: ServerSettings) => void;
  onLogout: () => void;
}

export const SettingsDrawer: React.FC<SettingsDrawerProps> = ({
  open,
  settings,
  onClose,
  onSaved,
  onLogout,
}) => {
  const [webhookUrl, setWebhookUrl] = useState('');
  const [anchorName, setAnchorName] = useState('cheese_atba_shooter');
  const [saving, setSaving] = useState(false);
  const [testMsg, setTestMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!open || !settings) return;
    setWebhookUrl(settings.default_webhook_url || '');
    setAnchorName(settings.elo_anchor_name || 'cheese_atba_shooter');
    setTestMsg(null);
  }, [open, settings]);

  if (!open) return null;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const updated = await api.saveSettings({
        default_webhook_url: webhookUrl.trim(),
        elo_anchor_name: anchorName.trim() || 'cheese_atba_shooter',
      });
      onSaved(updated);
      onClose();
    } finally {
      setSaving(false);
    }
  };

  const handleTest = async () => {
    setTestMsg('Testing webhook…');
    try {
      const res = await api.testWebhook(webhookUrl.trim());
      setTestMsg(res.ok ? `Delivered (HTTP ${res.status_code})` : `Failed: ${res.error || res.status_code}`);
    } catch (err) {
      setTestMsg(`Failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div
        className="drawer-panel"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label="Settings"
      >
        <div className="drawer-header">
          <div className="section-label">Server Settings</div>
          <button type="button" className="btn-control" onClick={onClose}>
            Close
          </button>
        </div>

        <form
          onSubmit={handleSave}
          style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}
        >
          <div className="drawer-body">
            <div className="form-field">
              <label className="form-label" htmlFor="default-wh">
                Default Alert Webhook URL
              </label>
              <div style={{ display: 'flex', gap: '8px' }}>
                <input
                  id="default-wh"
                  className="input-control mono"
                  value={webhookUrl}
                  onChange={(e) => setWebhookUrl(e.target.value)}
                  placeholder="https://discord.com/api/webhooks/... or https://ntfy.sh/..."
                />
                <button type="button" className="btn-control" onClick={handleTest}>
                  Test
                </button>
              </div>
              {testMsg && <span className="dim-text" style={{ fontSize: '11px' }}>{testMsg}</span>}
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="elo-anchor">
                B-T Elo Reference Anchor (RLGym scale: 1v1=1,102 · 2v2=1,596 · 3v3=1,512)
              </label>
              <input
                id="elo-anchor"
                className="input-control mono"
                value={anchorName}
                onChange={(e) => setAnchorName(e.target.value)}
              />
            </div>

            {settings && (
              <div className="config-group">
                <div className="config-group-title">Telemetry Store</div>
                <table className="kv-table">
                  <tbody>
                    <tr>
                      <td className="kv-key">Ingest Auth</td>
                      <td className="kv-val">
                        {settings.ingest_auth_enabled ? 'Bearer Token Active' : 'Open (Local Dev)'}
                      </td>
                    </tr>
                    <tr>
                      <td className="kv-key">UI Auth</td>
                      <td className="kv-val">
                        {settings.ui_auth_enabled ? 'Passphrase Active' : 'Open (Local Dev)'}
                      </td>
                    </tr>
                    <tr>
                      <td className="kv-key">Heartbeat Stale Timeout</td>
                      <td className="kv-val">{settings.stale_seconds}s</td>
                    </tr>
                    {Object.entries(settings.counts).map(([k, v]) => (
                      <tr key={k}>
                        <td className="kv-key">{k}</td>
                        <td className="kv-val">{v.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <div className="toolbar-group">
              <a
                href="/api/v1/backup"
                className="btn-control"
                style={{ textDecoration: 'none' }}
              >
                Download SQLite Backup
              </a>
              {settings?.ui_auth_enabled && (
                <button type="button" className="btn-control" onClick={onLogout}>
                  Sign Out
                </button>
              )}
            </div>
          </div>

          <div className="drawer-footer">
            <span className="dim-text" style={{ fontSize: '11px' }}>
              SQLite WAL · Ingest API v1
            </span>
            <button type="submit" className="btn-primary" disabled={saving}>
              {saving ? 'Saving…' : 'Save Settings'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
