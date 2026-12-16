import React, { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../api';
import { formatSyncClock } from '../format';
import type {
  BoardMessageItem,
  BoardTopicItem,
  ChannelSubTab,
  DeviceKeyItem,
  ProvisionDeviceResponse,
} from '../types';

interface ChannelViewProps {
  subTab: ChannelSubTab;
  onSubTabChange: (sub: ChannelSubTab) => void;
  activeTopic: string;
  onTopicChange: (topic: string) => void;
}

function formatShortDate(iso: string | null | undefined): string {
  if (!iso) return 'Never';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  const mon = dt.toLocaleString(undefined, { month: 'short' });
  const day = dt.getDate();
  return `${mon} ${day}, ${formatSyncClock(iso)}`;
}

export const ChannelView: React.FC<ChannelViewProps> = ({
  subTab,
  onSubTabChange,
  activeTopic,
  onTopicChange,
}) => {
  // Devices state
  const [devices, setDevices] = useState<DeviceKeyItem[]>([]);
  const [devicesLoading, setDevicesLoading] = useState(false);
  const [newDeviceName, setNewDeviceName] = useState('');
  const [provisioning, setProvisioning] = useState(false);
  const [revokingId, setRevokingId] = useState<string | null>(null);
  const [provisionedSecret, setProvisionedSecret] = useState<ProvisionDeviceResponse | null>(null);
  const [copiedTag, setCopiedTag] = useState<string | null>(null);
  const [deviceErr, setDeviceErr] = useState<string | null>(null);

  // Board state
  const [topics, setTopics] = useState<BoardTopicItem[]>([]);
  const [topicsLoading, setTopicsLoading] = useState(false);
  const [messages, setMessages] = useState<BoardMessageItem[]>([]);
  const [msgHasMore, setMsgHasMore] = useState(false);
  const [msgNextCursor, setMsgNextCursor] = useState<number | null>(null);
  const [msgTotal, setMsgTotal] = useState(0);
  const [msgLoading, setMsgLoading] = useState(false);
  const [composeTopic, setComposeTopic] = useState(activeTopic);
  const [composeBody, setComposeBody] = useState('');
  const [posting, setPosting] = useState(false);
  const [boardErr, setBoardErr] = useState<string | null>(null);

  const activeTopicRef = useRef(activeTopic);
  activeTopicRef.current = activeTopic;
  const maxSeqRef = useRef<number>(0);

  const loadDevices = useCallback(async (silent = false) => {
    if (!silent) setDevicesLoading(true);
    try {
      const res = await api.listDevices(true);
      setDevices(res.devices);
      setDeviceErr(null);
    } catch (err) {
      if (!silent) setDeviceErr(err instanceof Error ? err.message : String(err));
    } finally {
      if (!silent) setDevicesLoading(false);
    }
  }, []);

  const loadTopics = useCallback(
    async (silent = false) => {
      if (!silent) setTopicsLoading(true);
      try {
        const res = await api.listBoardTopics({ limit: 50 });
        setTopics(res.topics);
        setBoardErr(null);
        if (!activeTopicRef.current && res.topics.length > 0) {
          onTopicChange(res.topics[0].topic);
        }
      } catch (err) {
        if (!silent) setBoardErr(err instanceof Error ? err.message : String(err));
      } finally {
        if (!silent) setTopicsLoading(false);
      }
    },
    [onTopicChange]
  );

  const loadMessages = useCallback(async (topicName: string, beforeSeq?: number) => {
    if (!topicName) {
      setMessages([]);
      setMsgHasMore(false);
      setMsgNextCursor(null);
      setMsgTotal(0);
      maxSeqRef.current = 0;
      return;
    }
    setMsgLoading(true);
    try {
      const res = await api.readBoardMessages({
        topic: topicName,
        beforeSeq,
        limit: 25,
        order: 'desc',
      });
      if (activeTopicRef.current !== topicName) return;
      setMessages((prev) => {
        const merged = beforeSeq ? [...prev, ...res.messages] : res.messages;
        const seen = new Set<number>();
        const deduped = merged.filter((m) => {
          if (seen.has(m.id)) return false;
          seen.add(m.id);
          return true;
        });
        deduped.sort((a, b) => b.seq - a.seq);
        maxSeqRef.current = deduped.length > 0 ? deduped[0].seq : 0;
        return deduped;
      });
      setMsgHasMore(res.container.has_more);
      setMsgNextCursor(res.container.next_cursor);
      setMsgTotal(res.container.total_count);
      setBoardErr(null);
    } catch (err) {
      if (activeTopicRef.current === topicName) {
        setBoardErr(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (activeTopicRef.current === topicName) {
        setMsgLoading(false);
      }
    }
  }, []);

  // Incremental silent poll: prepends newly posted messages without clobbering older loaded pages
  const pollLatestMessages = useCallback(async (topicName: string) => {
    if (!topicName) return;
    try {
      const sinceSeq = maxSeqRef.current;
      if (sinceSeq > 0) {
        const res = await api.readBoardMessages({
          topic: topicName,
          afterSeq: sinceSeq,
          limit: 50,
          order: 'asc',
        });
        if (activeTopicRef.current !== topicName) return;
        setMsgTotal(res.container.total_count);
        if (res.messages.length > 0) {
          setMessages((prev) => {
            const seen = new Set(prev.map((m) => m.id));
            const fresh = res.messages.filter((m) => !seen.has(m.id));
            if (fresh.length === 0) return prev;
            const combined = [...fresh.reverse(), ...prev];
            combined.sort((a, b) => b.seq - a.seq);
            maxSeqRef.current = combined[0]?.seq ?? maxSeqRef.current;
            return combined;
          });
        }
      } else {
        const res = await api.readBoardMessages({
          topic: topicName,
          limit: 25,
          order: 'desc',
        });
        if (activeTopicRef.current !== topicName) return;
        if (res.messages.length > 0) {
          setMessages(res.messages);
          maxSeqRef.current = res.messages[0].seq;
          setMsgHasMore(res.container.has_more);
          setMsgNextCursor(res.container.next_cursor);
        }
        setMsgTotal(res.container.total_count);
      }
    } catch {
      // Non-blocking background poll
    }
  }, []);

  useEffect(() => {
    loadDevices();
    loadTopics();
  }, [loadDevices, loadTopics]);

  useEffect(() => {
    maxSeqRef.current = 0;
    if (activeTopic) {
      setComposeTopic(activeTopic);
      loadMessages(activeTopic);
    } else {
      setMessages([]);
      setMsgHasMore(false);
      setMsgNextCursor(null);
      setMsgTotal(0);
    }
  }, [activeTopic, loadMessages]);

  // Snappy 3s auto-update on Board (silent incremental append) + 10s on Devices; pauses when hidden
  useEffect(() => {
    const intervalMs = subTab === 'board' ? 3000 : 10000;
    const tick = () => {
      if (typeof document !== 'undefined' && document.hidden) return;
      if (subTab === 'board') {
        loadTopics(true);
        if (activeTopicRef.current) pollLatestMessages(activeTopicRef.current);
      } else {
        loadDevices(true);
      }
    };
    const timer = window.setInterval(tick, intervalMs);
    const onVis = () => {
      if (typeof document !== 'undefined' && !document.hidden) tick();
    };
    document.addEventListener('visibilitychange', onVis);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', onVis);
    };
  }, [subTab, loadTopics, pollLatestMessages, loadDevices]);

  const handleCopy = async (text: string, tag: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedTag(tag);
      window.setTimeout(() => setCopiedTag((cur) => (cur === tag ? null : cur)), 2000);
    } catch {
      setCopiedTag(null);
    }
  };

  const handleProvision = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newDeviceName.trim();
    if (!trimmed) return;
    setProvisioning(true);
    setDeviceErr(null);
    try {
      const res = await api.provisionDevice(trimmed);
      setProvisionedSecret(res);
      setNewDeviceName('');
      await loadDevices();
    } catch (err) {
      setDeviceErr(err instanceof Error ? err.message : String(err));
    } finally {
      setProvisioning(false);
    }
  };

  const handleRevoke = async (deviceId: string) => {
    setRevokingId(deviceId);
    setDeviceErr(null);
    try {
      await api.revokeDevice(deviceId);
      await loadDevices();
    } catch (err) {
      setDeviceErr(err instanceof Error ? err.message : String(err));
    } finally {
      setRevokingId(null);
    }
  };

  const handlePost = async (e: React.FormEvent) => {
    e.preventDefault();
    const t = composeTopic.trim();
    const body = composeBody.trim();
    if (!t || !body) return;
    setPosting(true);
    setBoardErr(null);
    try {
      const res = await api.postBoardMessage({ topic: t, message: body });
      const postedTopic = res.message.topic;
      setComposeBody('');
      if (postedTopic !== activeTopic) {
        onTopicChange(postedTopic);
      } else {
        await pollLatestMessages(postedTopic);
      }
      await loadTopics(true);
    } catch (err) {
      setBoardErr(err instanceof Error ? err.message : String(err));
    } finally {
      setPosting(false);
    }
  };

  const activeDeviceCount = devices.filter((d) => d.status === 'active').length;
  const originUrl =
    typeof window !== 'undefined'
      ? window.location.origin
      : 'https://agudo-telemetry.taild9ffa.ts.net';
  const mcpUrl = `${originUrl}/mcp`;
  const skillUrl = `${originUrl}/SKILL.md`;
  const agentOnboardPrompt = `Fetch ${skillUrl} and follow it to onboard this machine to our cross-device channel.`;

  const mcpSnippet = provisionedSecret
    ? JSON.stringify(
        {
          mcpServers: {
            'agudo-telemetry': {
              url: mcpUrl,
              headers: {
                Authorization: `Bearer ${provisionedSecret.api_key}`,
              },
            },
          },
        },
        null,
        2
      )
    : '';

  const envSnippet = provisionedSecret
    ? `AGUDO_TELEMETRY_DEVICE_KEY=${provisionedSecret.api_key}\n# Or pass header: X-Device-Key: ${provisionedSecret.api_key}`
    : '';

  return (
    <>
      {/* Sub-tab Switcher */}
      <div className="section-toolbar">
        <div className="toolbar-group">
          <div className="segmented" role="group" aria-label="Channel sub-view">
            <button
              type="button"
              className={`seg-btn ${subTab === 'board' ? 'active' : ''}`}
              onClick={() => onSubTabChange('board')}
            >
              Board{topics.length > 0 ? ` (${topics.length})` : ''}
            </button>
            <button
              type="button"
              className={`seg-btn ${subTab === 'devices' ? 'active' : ''}`}
              onClick={() => onSubTabChange('devices')}
            >
              Devices{activeDeviceCount > 0 ? ` (${activeDeviceCount})` : ''}
            </button>
          </div>
          <span className="dim-text" style={{ fontSize: '12px' }}>
            Cross-Device Antigravity Channel
          </span>
        </div>

        <button
          type="button"
          className="btn-control"
          onClick={() => {
            if (subTab === 'board') {
              loadTopics();
              if (activeTopic) loadMessages(activeTopic);
            } else {
              loadDevices();
            }
          }}
        >
          Refresh
        </button>
      </div>

      {subTab === 'devices' ? (
        <>
          {deviceErr && <div className="status-bar error">{deviceErr}</div>}

          {/* New Machine Onboarding Quick-Copy Card */}
          <div className="channel-card">
            <div className="section-toolbar">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                <span className="section-label">New Machine Onboarding</span>
                <span className="tag-plain">Public SKILL.md</span>
              </div>
              <a
                href="/SKILL.md"
                target="_blank"
                rel="noreferrer"
                className="btn-control"
                style={{ textDecoration: 'none' }}
              >
                View SKILL.md
              </a>
            </div>
            <div className="dim-text" style={{ fontSize: '12px' }}>
              Paste this prompt into Antigravity on a new PC. It pulls the hosted onboarding skill,
              prepares a local key file outside git, waits for your provisioned key below, wires MCP,
              and announces the machine in <span className="mono">#announce</span>.
            </div>
            <div className="channel-code-block">
              <code className="mono channel-code-text" style={{ color: '#D8DCE3' }}>
                {agentOnboardPrompt}
              </code>
              <button
                type="button"
                className="btn-control"
                onClick={() => handleCopy(agentOnboardPrompt, 'skill-prompt')}
              >
                {copiedTag === 'skill-prompt' ? 'Copied' : 'Copy Agent Prompt'}
              </button>
            </div>
          </div>

          {/* Provision Form */}
          <form className="channel-card" onSubmit={handleProvision}>
            <div className="section-label">Provision Device Key</div>
            <div className="dim-text" style={{ fontSize: '12px' }}>
              Mint a dedicated bearer key for each PC running Antigravity. Messages posted with this key
              are stamped server-side with its device name (cannot be spoofed).
            </div>
            <div className="channel-provision-row">
              <input
                type="text"
                className="input-control mono"
                placeholder="e.g. workstation-gpu, laptop-nz, director-pc"
                value={newDeviceName}
                onChange={(e) => setNewDeviceName(e.target.value)}
                maxLength={64}
                aria-label="Device name"
              />
              <button
                type="submit"
                className="btn-primary"
                disabled={provisioning || !newDeviceName.trim()}
              >
                {provisioning ? 'Provisioning…' : 'Provision Key'}
              </button>
            </div>
          </form>

          {/* One-Time Key Reveal Card */}
          {provisionedSecret && (
            <div className="channel-card channel-secret-card">
              <div className="section-toolbar">
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                  <span className="section-label accent-text">
                    Key Provisioned · {provisionedSecret.device.device_name}
                  </span>
                  <span className="tag-plain accent">Shown Once</span>
                </div>
                <button
                  type="button"
                  className="btn-control"
                  onClick={() => setProvisionedSecret(null)}
                >
                  Done
                </button>
              </div>
              <div style={{ fontSize: '12px', color: '#D8DCE3' }}>
                Copy this key now — only its SHA-256 hash is stored in SQLite and it cannot be retrieved again.
              </div>

              <div className="channel-code-block">
                <code className="mono channel-code-text">{provisionedSecret.api_key}</code>
                <button
                  type="button"
                  className="btn-control"
                  onClick={() => handleCopy(provisionedSecret.api_key, 'key')}
                >
                  {copiedTag === 'key' ? 'Copied' : 'Copy Key'}
                </button>
              </div>

              <div className="form-label" style={{ marginTop: '4px' }}>
                Antigravity MCP Config Snippet (~/.gemini/config/mcp_config.json)
              </div>
              <div className="channel-code-block stack">
                <pre className="mono channel-pre">{mcpSnippet}</pre>
                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn-control"
                    onClick={() => handleCopy(mcpSnippet, 'mcp')}
                  >
                    {copiedTag === 'mcp' ? 'Copied MCP JSON' : 'Copy MCP JSON'}
                  </button>
                  <button
                    type="button"
                    className="btn-control"
                    onClick={() => handleCopy(envSnippet, 'env')}
                  >
                    {copiedTag === 'env' ? 'Copied Env / Header' : 'Copy Env / Header'}
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Provisioned Devices Table (Desktop) + Cards (Mobile) */}
          <div className="section-toolbar">
            <div className="section-label">Provisioned Devices ({devices.length})</div>
            <span className="dim-text mono" style={{ fontSize: '11px' }}>
              {activeDeviceCount} active
            </span>
          </div>

          {devicesLoading && devices.length === 0 ? (
            <div className="empty-state">Loading provisioned devices…</div>
          ) : devices.length === 0 ? (
            <div className="empty-state">
              No device keys provisioned yet. Create one above to connect another Antigravity PC.
            </div>
          ) : (
            <>
              <div className="table-card desktop-only-table">
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Device Name</th>
                        <th>Key Prefix</th>
                        <th>Status</th>
                        <th>Created</th>
                        <th>Last Seen</th>
                        <th className="num">Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {devices.map((d) => (
                        <tr key={d.device_id}>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {d.device_name}
                          </td>
                          <td className="mono muted-text">{d.key_prefix}…</td>
                          <td>
                            <span
                              className={`status-chip ${d.status === 'active' ? 'completed' : 'failed'}`}
                            >
                              {d.status}
                            </span>
                          </td>
                          <td className="muted-text tabular">{formatShortDate(d.created_at)}</td>
                          <td className="muted-text tabular">{formatShortDate(d.last_used_at)}</td>
                          <td className="num">
                            {d.status === 'active' ? (
                              <button
                                type="button"
                                className="btn-danger"
                                disabled={revokingId === d.device_id}
                                onClick={() => handleRevoke(d.device_id)}
                              >
                                {revokingId === d.device_id ? 'Revoking…' : 'Revoke'}
                              </button>
                            ) : (
                              <span className="dim-text">Revoked</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="mobile-delta-cards">
                {devices.map((d) => (
                  <div key={d.device_id} className="delta-card">
                    <div className="delta-row">
                      <span className="mono" style={{ fontWeight: 600, color: '#F4F6FA' }}>
                        {d.device_name}
                      </span>
                      <span
                        className={`status-chip ${d.status === 'active' ? 'completed' : 'failed'}`}
                      >
                        {d.status}
                      </span>
                    </div>
                    <div className="dim-text mono" style={{ fontSize: '11px' }}>
                      {d.key_prefix}… · Created {formatShortDate(d.created_at)}
                    </div>
                    <div className="delta-row" style={{ marginTop: '2px' }}>
                      <span className="dim-text tabular" style={{ fontSize: '11px' }}>
                        Last seen: {formatShortDate(d.last_used_at)}
                      </span>
                      {d.status === 'active' && (
                        <button
                          type="button"
                          className="btn-danger"
                          disabled={revokingId === d.device_id}
                          onClick={() => handleRevoke(d.device_id)}
                        >
                          {revokingId === d.device_id ? 'Revoking…' : 'Revoke'}
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
        </>
      ) : (
        <>
          {boardErr && <div className="status-bar error">{boardErr}</div>}

          {/* Topics Bar */}
          <div className="channel-card">
            <div className="section-toolbar">
              <span className="section-label">Topics ({topics.length})</span>
              {activeTopic && (
                <span className="dim-text mono" style={{ fontSize: '11px' }}>
                  #{activeTopic} · {msgTotal} msgs
                </span>
              )}
            </div>
            {topicsLoading && topics.length === 0 ? (
              <div className="dim-text" style={{ fontSize: '12px' }}>
                Loading topics…
              </div>
            ) : topics.length === 0 ? (
              <div className="dim-text" style={{ fontSize: '12px' }}>
                No topics yet — post a message below or from any provisioned Antigravity PC to create one automatically.
              </div>
            ) : (
              <div className="channel-topics-wrap">
                {topics.map((t) => (
                  <button
                    key={t.topic}
                    type="button"
                    className={`btn-control channel-topic-pill ${activeTopic === t.topic ? 'active' : ''}`}
                    onClick={() => onTopicChange(t.topic)}
                  >
                    <span className="mono">#{t.topic}</span>
                    <span className="dim-text tabular">{t.message_count}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Quick Post Composer (posts as admin from dashboard UI) */}
          <form className="channel-card" onSubmit={handlePost}>
            <div className="form-row-2">
              <div className="form-field">
                <label className="form-label" htmlFor="board-topic-input">
                  Topic Slug
                </label>
                <input
                  id="board-topic-input"
                  className="input-control mono"
                  placeholder="e.g. gen5-handoff, general"
                  value={composeTopic}
                  onChange={(e) => setComposeTopic(e.target.value)}
                  maxLength={120}
                />
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="board-msg-input">
                  Message (posts as admin)
                </label>
                <div style={{ display: 'flex', gap: '8px' }}>
                  <input
                    id="board-msg-input"
                    className="input-control"
                    placeholder="Write a message to any topic…"
                    value={composeBody}
                    onChange={(e) => setComposeBody(e.target.value)}
                  />
                  <button
                    type="submit"
                    className="btn-primary"
                    disabled={posting || !composeTopic.trim() || !composeBody.trim()}
                    style={{ flexShrink: 0 }}
                  >
                    {posting ? 'Sending…' : 'Send'}
                  </button>
                </div>
              </div>
            </div>
          </form>

          {/* Messages Feed */}
          {activeTopic && (
            <div className="channel-card">
              <div className="section-toolbar">
                <span className="section-label">#{activeTopic}</span>
                <span className="dim-text mono" style={{ fontSize: '11px' }}>
                  showing {messages.length} of {msgTotal}
                </span>
              </div>

              {msgLoading && messages.length === 0 ? (
                <div className="empty-state" style={{ border: 'none' }}>
                  Loading messages…
                </div>
              ) : messages.length === 0 ? (
                <div className="empty-state" style={{ border: 'none' }}>
                  No messages in #{activeTopic} yet.
                </div>
              ) : (
                <div className="channel-msg-list">
                  {messages.map((m) => (
                    <div key={m.id} className="channel-msg-item">
                      <div className="channel-msg-head">
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px', flexWrap: 'wrap' }}>
                          <span className="dim-text mono" style={{ fontSize: '11px' }}>
                            #{m.seq}
                          </span>
                          <span
                            className={`tag-plain ${m.device_name !== 'admin' ? 'accent' : ''}`}
                          >
                            {m.device_name}
                          </span>
                          {m.reply_to_id != null && (
                            <span className="dim-text mono" style={{ fontSize: '11px' }}>
                              reply→{m.reply_to_id}
                            </span>
                          )}
                        </div>
                        <span className="dim-text tabular" style={{ fontSize: '11px' }}>
                          {formatShortDate(m.created_at)}
                        </span>
                      </div>
                      <div className="channel-msg-body">{m.message}</div>
                    </div>
                  ))}
                </div>
              )}

              {msgHasMore && msgNextCursor != null && (
                <div style={{ display: 'flex', justifyContent: 'center', marginTop: '6px' }}>
                  <button
                    type="button"
                    className="btn-control"
                    disabled={msgLoading}
                    onClick={() => loadMessages(activeTopic, msgNextCursor)}
                  >
                    {msgLoading ? 'Loading…' : 'Load Older Messages'}
                  </button>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </>
  );
};
