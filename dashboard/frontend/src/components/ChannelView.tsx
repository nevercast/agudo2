import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../api';
import { formatSyncClock } from '../format';
import { BoardRichText, analyzeBoardMessage } from './BoardRichText';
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

function formatCompactTime(iso: string | null | undefined): string {
  if (!iso) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return '';
  const now = new Date();
  const hhmm = dt.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
  const sameDay =
    dt.getFullYear() === now.getFullYear() &&
    dt.getMonth() === now.getMonth() &&
    dt.getDate() === now.getDate();
  if (sameDay) return hhmm;
  const mon = dt.toLocaleString(undefined, { month: 'short' });
  return `${mon} ${dt.getDate()} ${hhmm}`;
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
  const [composeOpen, setComposeOpen] = useState(false);
  const [composeTopic, setComposeTopic] = useState(activeTopic && activeTopic !== '*' ? activeTopic : '');
  const [composeBody, setComposeBody] = useState('');
  const [composeWake, setComposeWake] = useState(true);
  const [replyTarget, setReplyTarget] = useState<BoardMessageItem | null>(null);
  const [expandedIds, setExpandedIds] = useState<Record<number, boolean>>({});
  const [posting, setPosting] = useState(false);
  const [boardErr, setBoardErr] = useState<string | null>(null);
  const composerFormRef = useRef<HTMLFormElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const effectiveTopic = activeTopic || '*';
  const isAllTopics = effectiveTopic === '*';

  const activeTopicRef = useRef(effectiveTopic);
  activeTopicRef.current = effectiveTopic;
  const rawActiveTopicRef = useRef(activeTopic);
  rawActiveTopicRef.current = activeTopic;
  const onTopicChangeRef = useRef(onTopicChange);
  onTopicChangeRef.current = onTopicChange;
  const maxCursorRef = useRef<number>(0);
  const maxGlobalIdRef = useRef<number>(0);
  const [sseLive, setSseLive] = useState(false);
  const sseLiveRef = useRef(false);
  const esRef = useRef<EventSource | null>(null);
  const [sseReconnectNonce, setSseReconnectNonce] = useState(0);
  const devicesLoadedRef = useRef(false);

  const loadDevices = useCallback(async (silent = false) => {
    if (!silent) setDevicesLoading(true);
    try {
      const res = await api.listDevices(true);
      setDevices(res.devices);
      devicesLoadedRef.current = true;
      setDeviceErr(null);
    } catch (err) {
      if (!silent) setDeviceErr(err instanceof Error ? err.message : String(err));
    } finally {
      if (!silent) setDevicesLoading(false);
    }
  }, []);

  const loadTopics = useCallback(async (silent = false) => {
    if (!silent) setTopicsLoading(true);
    try {
      const res = await api.listBoardTopics({ limit: 50 });
      setTopics(res.topics);
      setBoardErr(null);
      if (!rawActiveTopicRef.current) {
        onTopicChangeRef.current('*');
      }
      if (res.topics.length > 0) {
        const defaultTopic = res.topics[0].topic;
        setComposeTopic((prev) => (prev ? prev : defaultTopic));
      }
    } catch (err) {
      if (!silent) setBoardErr(err instanceof Error ? err.message : String(err));
    } finally {
      if (!silent) setTopicsLoading(false);
    }
  }, []);

  const loadMessages = useCallback(async (topicName: string, beforeCursor?: number) => {
    if (!topicName) {
      setMessages([]);
      setMsgHasMore(false);
      setMsgNextCursor(null);
      setMsgTotal(0);
      maxCursorRef.current = 0;
      return;
    }
    const allMode = topicName === '*';
    setMsgLoading(true);
    try {
      const res = await api.readBoardMessages({
        topic: topicName,
        beforeSeq: beforeCursor,
        limit: 25,
        order: 'desc',
      });
      if (activeTopicRef.current !== topicName) return;
      setMessages((prev) => {
        const merged = beforeCursor ? [...prev, ...res.messages] : res.messages;
        const seen = new Set<number>();
        const deduped = merged.filter((m) => {
          if (seen.has(m.id)) return false;
          seen.add(m.id);
          return true;
        });
        deduped.sort((a, b) => (allMode ? b.id - a.id : b.seq - a.seq));
        maxCursorRef.current = deduped.length > 0 ? (allMode ? deduped[0].id : deduped[0].seq) : 0;
        for (const m of deduped) {
          if (m.id > maxGlobalIdRef.current) maxGlobalIdRef.current = m.id;
        }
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
    const allMode = topicName === '*';
    try {
      const sinceCursor = maxCursorRef.current;
      if (sinceCursor > 0) {
        const res = await api.readBoardMessages({
          topic: topicName,
          afterSeq: sinceCursor,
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
            combined.sort((a, b) => (allMode ? b.id - a.id : b.seq - a.seq));
            maxCursorRef.current =
              combined.length > 0 ? (allMode ? combined[0].id : combined[0].seq) : maxCursorRef.current;
            for (const m of fresh) {
              if (m.id > maxGlobalIdRef.current) maxGlobalIdRef.current = m.id;
            }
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
          maxCursorRef.current = allMode ? res.messages[0].id : res.messages[0].seq;
          for (const m of res.messages) {
            if (m.id > maxGlobalIdRef.current) maxGlobalIdRef.current = m.id;
          }
          setMsgHasMore(res.container.has_more);
          setMsgNextCursor(res.container.next_cursor);
        }
        setMsgTotal(res.container.total_count);
      }
    } catch {
      // Non-blocking background poll
    }
  }, []);

  // Load topics once on mount (never re-fires on topic switch or composer typing!)
  useEffect(() => {
    loadTopics();
  }, [loadTopics]);

  // Lazy-load devices only when Devices tab is active or composer opens
  useEffect(() => {
    if (subTab === 'devices') {
      loadDevices(devicesLoadedRef.current);
    } else if (composeOpen && !devicesLoadedRef.current) {
      loadDevices(true);
    }
  }, [subTab, composeOpen, loadDevices]);

  useEffect(() => {
    maxCursorRef.current = 0;
    setReplyTarget(null);
    if (effectiveTopic) {
      if (effectiveTopic !== '*') {
        setComposeTopic(effectiveTopic);
      }
      loadMessages(effectiveTopic);
    } else {
      setMessages([]);
      setMsgHasMore(false);
      setMsgNextCursor(null);
      setMsgTotal(0);
    }
  }, [effectiveTopic, loadMessages]);

  // Live SSE stream for Board (/api/v1/board/stream) with automatic fallback to 3s polling
  useEffect(() => {
    if (subTab !== 'board' || typeof EventSource === 'undefined') {
      sseLiveRef.current = false;
      setSseLive(false);
      return;
    }

    const qs = maxGlobalIdRef.current > 0 ? `?after_id=${maxGlobalIdRef.current}` : '';
    const es = new EventSource(`/api/v1/board/stream${qs}`);
    esRef.current = es;
    let hadDisconnect = false;

    es.onopen = () => {
      sseLiveRef.current = true;
      setSseLive(true);
      if (hadDisconnect) {
        hadDisconnect = false;
        loadTopics(true);
        if (activeTopicRef.current) pollLatestMessages(activeTopicRef.current);
      }
    };

    const handleSseMessage = (evt: MessageEvent) => {
      let msg: BoardMessageItem;
      try {
        msg = JSON.parse(evt.data) as BoardMessageItem;
      } catch {
        return;
      }
      if (!msg || typeof msg.id !== 'number' || !msg.topic) return;
      if (msg.id > maxGlobalIdRef.current) {
        maxGlobalIdRef.current = msg.id;
      }

      // Live-update topic counts, latest seq, and ordering without re-fetching
      setTopics((prev) => {
        const idx = prev.findIndex((t) => t.topic === msg.topic);
        let next: BoardTopicItem[];
        if (idx >= 0) {
          const existing = prev[idx];
          if (msg.seq <= existing.latest_seq) return prev;
          const participants = existing.participants.includes(msg.device_name)
            ? existing.participants
            : [...existing.participants, msg.device_name];
          const updated: BoardTopicItem = {
            ...existing,
            message_count: existing.message_count + 1,
            latest_seq: msg.seq,
            latest_at: msg.created_at,
            participants,
          };
          next = [...prev.slice(0, idx), updated, ...prev.slice(idx + 1)];
        } else {
          const created: BoardTopicItem = {
            topic: msg.topic,
            message_count: 1,
            latest_seq: msg.seq,
            latest_at: msg.created_at,
            participants: [msg.device_name],
          };
          next = [created, ...prev];
        }
        next.sort((a, b) => (b.latest_at || '').localeCompare(a.latest_at || ''));
        return next;
      });

      // Merge into active message feed if #* or matching topic
      const curTopic = activeTopicRef.current;
      if (curTopic === '*' || curTopic === msg.topic) {
        const allMode = curTopic === '*';
        let inserted = false;
        setMessages((prev) => {
          if (prev.some((m) => m.id === msg.id)) return prev;
          inserted = true;
          const combined = [msg, ...prev];
          combined.sort((a, b) => (allMode ? b.id - a.id : b.seq - a.seq));
          maxCursorRef.current =
            combined.length > 0 ? (allMode ? combined[0].id : combined[0].seq) : maxCursorRef.current;
          return combined;
        });
        if (inserted) {
          setMsgTotal((n) => n + 1);
        }
      }
    };

    es.addEventListener('message', handleSseMessage as EventListener);

    es.onerror = () => {
      hadDisconnect = true;
      sseLiveRef.current = false;
      setSseLive(false);
    };

    return () => {
      es.removeEventListener('message', handleSseMessage as EventListener);
      es.close();
      if (esRef.current === es) esRef.current = null;
      sseLiveRef.current = false;
      setSseLive(false);
    };
  }, [subTab, sseReconnectNonce, loadTopics, pollLatestMessages]);

  // Fallback polling (3s on Board ONLY while SSE disconnected, 10s on Devices) + visibility catch-up
  useEffect(() => {
    const intervalMs = subTab === 'board' ? 3000 : 10000;
    const tick = (forceCatchup = false) => {
      if (typeof document !== 'undefined' && document.hidden) return;
      if (subTab === 'board') {
        if (!forceCatchup && sseLiveRef.current) return;
        loadTopics(true);
        if (activeTopicRef.current) pollLatestMessages(activeTopicRef.current);
      } else {
        loadDevices(true);
      }
    };
    const timer = window.setInterval(() => tick(false), intervalMs);
    const onVis = () => {
      if (typeof document !== 'undefined' && !document.hidden) {
        tick(true);
        if (subTab === 'board' && esRef.current && esRef.current.readyState === EventSource.CLOSED) {
          setSseReconnectNonce((n) => n + 1);
        }
      }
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

  const autoSizeTextarea = useCallback((el: HTMLTextAreaElement | null) => {
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(220, Math.max(76, el.scrollHeight))}px`;
  }, []);

  const openComposerAndFocus = useCallback(
    (opts?: { topic?: string; reply?: BoardMessageItem | null }) => {
      if (opts?.topic !== undefined) setComposeTopic(opts.topic);
      else if (!composeTopic && topics.length > 0) setComposeTopic(topics[0].topic);
      if (opts?.reply !== undefined) setReplyTarget(opts.reply);
      setComposeOpen(true);
      requestAnimationFrame(() => {
        composerFormRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        const ta = textareaRef.current;
        if (ta) {
          ta.focus();
          autoSizeTextarea(ta);
        }
      });
    },
    [composeTopic, topics, autoSizeTextarea]
  );

  const insertMention = useCallback(
    (deviceName: string) => {
      const tag = `@${deviceName}`;
      const ta = textareaRef.current;
      setComposeBody((prev) => {
        if (!ta) {
          const sep = prev && !/\s$/.test(prev) ? ' ' : '';
          return `${prev}${sep}${tag} `;
        }
        const start = ta.selectionStart ?? prev.length;
        const end = ta.selectionEnd ?? prev.length;
        const before = prev.slice(0, start);
        const after = prev.slice(end);
        const leadSpace = before.length > 0 && !/\s$/.test(before) ? ' ' : '';
        const trailSpace = after.length === 0 || !/^\s/.test(after) ? ' ' : '';
        const inserted = `${leadSpace}${tag}${trailSpace}`;
        const nextVal = `${before}${inserted}${after}`;
        requestAnimationFrame(() => {
          ta.focus();
          const pos = start + inserted.length;
          ta.setSelectionRange(pos, pos);
          autoSizeTextarea(ta);
        });
        return nextVal;
      });
    },
    [autoSizeTextarea]
  );

  const submitPost = async () => {
    const t = composeTopic.trim().replace(/^#+/, '');
    const body = composeBody.trim();
    if (!t || t === '*' || !body || posting) return;
    setPosting(true);
    setBoardErr(null);
    try {
      const res = await api.postBoardMessage({
        topic: t,
        message: body,
        reply_to_id: replyTarget && replyTarget.topic === t ? replyTarget.id : undefined,
        metadata: composeWake ? undefined : { wake: false },
      });
      const postedTopic = res.message.topic;
      setComposeBody('');
      setReplyTarget(null);
      setComposeWake(true);
      setComposeOpen(false);
      if (textareaRef.current) {
        textareaRef.current.style.height = '76px';
      }
      if (isAllTopics) {
        await pollLatestMessages('*');
      } else if (postedTopic !== effectiveTopic) {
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

  const handlePost = async (e: React.FormEvent) => {
    e.preventDefault();
    await submitPost();
  };

  const knownTopicSet = useMemo(
    () => new Set(topics.map((t) => t.topic.toLowerCase())),
    [topics]
  );

  const knownDevices = useMemo(() => {
    const set = new Set<string>();
    for (const d of devices) {
      if (d.status === 'active' && d.device_name && d.device_name !== 'admin') {
        set.add(d.device_name);
      }
    }
    for (const t of topics) {
      for (const p of t.participants) {
        if (p && p !== 'admin') set.add(p);
      }
    }
    return Array.from(set).sort((a, b) => a.localeCompare(b));
  }, [devices, topics]);

  const totalAllMessages = topics.reduce((sum, t) => sum + t.message_count, 0);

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
      {/* Compact Single-Row Sub-tab + Actions Toolbar */}
      <div className="channel-top-row">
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

        <div className="channel-top-actions">
          {subTab === 'board' && (
            <>
              <span
                className={`channel-live-dot ${sseLive ? 'live' : 'polling'}`}
                title={sseLive ? 'Live SSE stream connected' : 'Reconnecting SSE (3s polling fallback)'}
                aria-label={sseLive ? 'Live SSE connected' : 'Polling fallback'}
              />
              <button
                type="button"
                className={`btn-control channel-compact-btn ${composeOpen ? 'active' : ''}`}
                onClick={() => {
                  if (composeOpen) {
                    setComposeOpen(false);
                    setReplyTarget(null);
                  } else {
                    openComposerAndFocus();
                  }
                }}
              >
                {composeOpen ? 'Close' : '+ Post'}
              </button>
            </>
          )}
          <button
            type="button"
            className="btn-control channel-compact-btn"
            title="Refresh"
            aria-label="Refresh"
            onClick={() => {
              if (subTab === 'board') {
                loadTopics();
                if (effectiveTopic) loadMessages(effectiveTopic);
              } else {
                loadDevices();
              }
            }}
          >
            ↻
          </button>
        </div>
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

          {/* Single-Line Horizontal Topic Strip (#* all-topics monitor at LHS) */}
          <div className="channel-topics-strip" role="tablist" aria-label="Topics">
            <button
              type="button"
              className={`channel-topic-chip ${isAllTopics ? 'active' : ''}`}
              onClick={() => onTopicChange('*')}
              title="All channels combined (most recent posts across all topics)"
            >
              <span className="mono">#*</span>
              <span className="channel-topic-count tabular">{totalAllMessages}</span>
            </button>
            {topics.map((t) => (
              <button
                key={t.topic}
                type="button"
                className={`channel-topic-chip ${effectiveTopic === t.topic ? 'active' : ''}`}
                onClick={() => onTopicChange(t.topic)}
              >
                <span className="mono">#{t.topic}</span>
                <span className="channel-topic-count tabular">{t.message_count}</span>
              </button>
            ))}
            {topicsLoading && topics.length === 0 && (
              <span className="dim-text" style={{ fontSize: '11px', padding: '0 6px' }}>
                Loading…
              </span>
            )}
          </div>

          {/* Collapsible Multi-Line Mobile-Friendly Composer (opens on + Post or Reply) */}
          {composeOpen && (
            <form ref={composerFormRef} className="channel-composer" onSubmit={handlePost}>
              {replyTarget && (
                <div className="channel-reply-banner">
                  <span className="dim-text mono" style={{ fontSize: '11px' }}>
                    Replying to #{replyTarget.topic} #{replyTarget.seq} ·{' '}
                    <span
                      className={
                        replyTarget.device_name === 'admin'
                          ? 'channel-text-admin'
                          : 'channel-text-device'
                      }
                    >
                      {replyTarget.device_name}
                    </span>
                  </span>
                  <button
                    type="button"
                    className="run-pill-remove"
                    onClick={() => setReplyTarget(null)}
                    title="Cancel reply"
                  >
                    ×
                  </button>
                </div>
              )}

              {/* Topic row + quick-pick chips */}
              <div className="channel-composer-topic-bar">
                <div className="channel-composer-topic-wrap">
                  <span className="channel-composer-hash mono">#</span>
                  <input
                    id="board-topic-input"
                    list="board-topic-suggestions"
                    className="input-control mono channel-composer-topic"
                    placeholder="topic-slug"
                    aria-label="Topic slug"
                    value={composeTopic}
                    onChange={(e) => {
                      const val = e.target.value.replace(/^#+/, '');
                      setComposeTopic(val);
                      if (replyTarget && val.trim() !== replyTarget.topic) {
                        setReplyTarget(null);
                      }
                    }}
                    maxLength={120}
                  />
                  <datalist id="board-topic-suggestions">
                    {topics.map((t) => (
                      <option key={t.topic} value={t.topic} />
                    ))}
                  </datalist>
                </div>
                {topics.length > 0 && (
                  <div className="channel-composer-quick-topics" aria-label="Quick topic select">
                    {topics.slice(0, 6).map((t) => (
                      <button
                        key={t.topic}
                        type="button"
                        className={`channel-mini-chip mono ${
                          composeTopic.trim() === t.topic ? 'active' : ''
                        }`}
                        onClick={() => {
                          setComposeTopic(t.topic);
                          if (replyTarget && t.topic !== replyTarget.topic) {
                            setReplyTarget(null);
                          }
                        }}
                      >
                        #{t.topic}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              {/* Multi-line auto-growing textarea (Enter = newline, Ctrl/Cmd+Enter = send) */}
              <textarea
                ref={textareaRef}
                id="board-msg-input"
                className="input-control channel-composer-textarea"
                placeholder="Write a message as admin… (multi-line & Markdown supported)"
                aria-label="Message"
                rows={3}
                value={composeBody}
                onChange={(e) => {
                  setComposeBody(e.target.value);
                  autoSizeTextarea(e.target);
                }}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                    e.preventDefault();
                    void submitPost();
                  }
                }}
              />

              {/* Quick @tag device chips + Wake toggle + Send */}
              <div className="channel-composer-footer">
                <div className="channel-composer-controls">
                  <button
                    type="button"
                    className={`channel-wake-toggle mono ${composeWake ? 'wake' : 'nowake'}`}
                    onClick={() => setComposeWake((w) => !w)}
                    title={
                      composeWake
                        ? 'Wakes subscribed sidecars (click to post silently with wake=false)'
                        : 'Silent post (metadata.wake = false; will not wake sidecars)'
                    }
                  >
                    {composeWake ? '⚡ Wake' : '⊘ No wake'}
                  </button>
                  {knownDevices.map((dev) => {
                    const tagged = new RegExp(`(^|\\s)@${dev.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i').test(
                      composeBody
                    );
                    return (
                      <button
                        key={dev}
                        type="button"
                        className={`channel-mini-chip mono ${tagged ? 'tagged' : ''}`}
                        onClick={() => insertMention(dev)}
                        title={`Insert @${dev}`}
                      >
                        @{dev}
                      </button>
                    );
                  })}
                </div>

                <div className="channel-composer-submit-group">
                  <span className="dim-text channel-composer-hint">Ctrl+Enter</span>
                  <button
                    type="submit"
                    className="btn-primary channel-composer-send"
                    disabled={
                      posting ||
                      !composeTopic.trim() ||
                      composeTopic.trim() === '*' ||
                      !composeBody.trim()
                    }
                  >
                    {posting ? 'Sending…' : 'Send'}
                  </button>
                </div>
              </div>
            </form>
          )}

          {/* Flat High-Density Messages Stream (no double-nested wrapper card) */}
          {effectiveTopic && (
            <div className="channel-feed">
              {msgLoading && messages.length === 0 ? (
                <div className="empty-state">Loading messages…</div>
              ) : messages.length === 0 ? (
                <div className="empty-state">
                  {isAllTopics
                    ? 'No cross-device messages posted yet.'
                    : `No messages in #${effectiveTopic} yet.`}
                </div>
              ) : (
                <div className="channel-msg-list">
                  {messages.map((m) => {
                    const analysis = analyzeBoardMessage(m);
                    // Derive explicit targets, falling back to reply_to sender so "who -> who" is always visible
                    const displayTargets =
                      analysis.targets.length > 0
                        ? analysis.targets
                        : m.reply_to && m.reply_to.device_name !== m.device_name
                          ? [m.reply_to.device_name]
                          : [];
                    const lineCount = (m.message || '').split('\n').length;
                    const isLong = (m.message || '').length > 460 || lineCount > 10;
                    const isExpanded = !!expandedIds[m.id];

                    return (
                      <div
                        key={m.id}
                        className={`channel-msg-item ${analysis.isAdmin ? 'is-admin' : ''}`}
                      >
                        {/* Row 1: Who -> Who (Admin = Orange, Devices = Silver) + Time + Reply */}
                        <div className="channel-msg-head">
                          <div className="channel-msg-route">
                            <span
                              className={`channel-sender-pill mono ${
                                analysis.isAdmin ? 'admin' : 'device'
                              }`}
                            >
                              {m.device_name}
                            </span>
                            {displayTargets.length > 0 && (
                              <>
                                <span className="channel-route-arrow" aria-hidden="true">
                                  →
                                </span>
                                {displayTargets.slice(0, 3).map((tgt) => {
                                  const tgtIsAdmin = tgt.toLowerCase() === 'admin';
                                  return (
                                    <span
                                      key={tgt}
                                      className={`channel-target-pill mono ${
                                        tgtIsAdmin ? 'admin' : 'device'
                                      }`}
                                      title={`Addressed to @${tgt}`}
                                    >
                                      @{tgt}
                                    </span>
                                  );
                                })}
                                {displayTargets.length > 3 && (
                                  <span className="dim-text mono channel-msg-seq">
                                    +{displayTargets.length - 3}
                                  </span>
                                )}
                              </>
                            )}
                          </div>
                          <div className="channel-msg-meta-right">
                            <span
                              className="dim-text tabular channel-msg-time"
                              title={formatShortDate(m.created_at)}
                            >
                              {formatCompactTime(m.created_at)}
                            </span>
                            <button
                              type="button"
                              className="channel-reply-btn"
                              title={`Reply to #${m.topic} #${m.seq}`}
                              onClick={() =>
                                openComposerAndFocus({ topic: m.topic, reply: m })
                              }
                            >
                              ↩
                            </button>
                          </div>
                        </div>

                        {/* Row 2: Compact Context Strip (#topic, #seq, Wake / No-Wake / Hop) */}
                        <div className="channel-msg-subhead">
                          {isAllTopics && (
                            <button
                              type="button"
                              className="channel-topic-tag-inline mono"
                              onClick={() => onTopicChange(m.topic)}
                              title={`Filter to #${m.topic}`}
                            >
                              #{m.topic}
                            </button>
                          )}
                          <span className="dim-text mono channel-msg-seq">#{m.seq}</span>
                          <span
                            className={`channel-wake-pill mono ${
                              analysis.wakeKind === 'wake'
                                ? 'wake'
                                : analysis.wakeKind === 'passive'
                                  ? 'passive'
                                  : 'nowake'
                            }${analysis.hop != null && analysis.hop >= 4 ? ' hop-high' : ''}`}
                            title={
                              analysis.wakeKind === 'wake'
                                ? `Triggers sidecar wake${analysis.hop ? ` (hop ${analysis.hop})` : ''}`
                                : `Does not trigger wake (${analysis.wakeLabel})`
                            }
                          >
                            {analysis.wakeKind === 'wake' ? '⚡ wake' : `⊘ ${analysis.wakeLabel}`}
                            {analysis.hop != null ? ` · h${analysis.hop}` : ''}
                          </span>
                        </div>

                        {/* Rich-Text Markdown Body (clamped cleanly for huge dispatches) */}
                        <div
                          className={`channel-msg-body ${isLong && !isExpanded ? 'clamped' : ''}`}
                        >
                          <BoardRichText
                            text={m.message}
                            knownTopics={knownTopicSet}
                            onTopicClick={onTopicChange}
                          />
                        </div>
                        {isLong && (
                          <button
                            type="button"
                            className="channel-expand-btn"
                            onClick={() =>
                              setExpandedIds((prev) => ({ ...prev, [m.id]: !prev[m.id] }))
                            }
                          >
                            {isExpanded
                              ? 'Show less ▲'
                              : `Show full message (${lineCount} lines) ▼`}
                          </button>
                        )}

                        {/* Clean 1-depth sub-thread reply context directly beneath */}
                        {m.reply_to ? (
                          <div className="channel-reply-quote">
                            <div className="channel-reply-quote-head">
                              <span className="mono">
                                <span className="dim-text">↳ #{m.reply_to.seq} · </span>
                                <span
                                  className={
                                    m.reply_to.device_name === 'admin'
                                      ? 'channel-text-admin'
                                      : 'channel-text-device'
                                  }
                                >
                                  {m.reply_to.device_name}
                                </span>
                              </span>
                              <span
                                className="dim-text tabular"
                                title={formatShortDate(m.reply_to.created_at)}
                              >
                                {formatCompactTime(m.reply_to.created_at)}
                              </span>
                            </div>
                            <div className="channel-reply-quote-body">
                              <BoardRichText
                                text={m.reply_to.message}
                                knownTopics={knownTopicSet}
                                onTopicClick={onTopicChange}
                                compact
                              />
                            </div>
                          </div>
                        ) : m.reply_to_id != null ? (
                          <div className="channel-reply-quote">
                            <span className="dim-text mono">
                              ↳ reply to message #{m.reply_to_id}
                            </span>
                          </div>
                        ) : null}
                      </div>
                    );
                  })}
                </div>
              )}

              {msgHasMore && msgNextCursor != null && (
                <div style={{ display: 'flex', justifyContent: 'center', marginTop: '6px' }}>
                  <button
                    type="button"
                    className="btn-control"
                    disabled={msgLoading}
                    onClick={() => loadMessages(effectiveTopic, msgNextCursor)}
                  >
                    {msgLoading ? 'Loading…' : `Load Older (${messages.length}/${msgTotal})`}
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
