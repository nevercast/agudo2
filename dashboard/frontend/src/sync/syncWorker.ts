/// <reference lib="webworker" />
/**
 * Dedicated Sync Web Worker for Agudo Telemetry Dashboard.
 *
 * Works natively on both Desktop Chrome and iPhone 15 Safari (no SharedWorker dependency).
 * - Uses BroadcastChannel('agudo-sync-v1') leader election so multiple open tabs share
 *   ONE single SSE connection to /api/v1/sync/stream.
 * - Persists { bootId, lastRev } in IndexedDB so reconnects & page reloads catch up cleanly.
 * - Emits surgical scope invalidation messages back to the main thread / sibling tabs.
 */
import { createStore, get, set } from 'idb-keyval';

export interface SyncInvalidationEvent {
  rev: number;
  boot_id: string;
  scope: string;
  run_id?: string;
  topic?: string;
  ts?: number;
}

export interface WorkerToMainMessage {
  type: 'status' | 'invalidate';
  live?: boolean;
  isLeader?: boolean;
  rev?: number;
  bootId?: string;
  resync?: boolean;
  events?: SyncInvalidationEvent[];
}

interface MainToWorkerMessage {
  type: 'start' | 'stop' | 'visibility' | 'ping';
  hidden?: boolean;
}

interface CursorState {
  bootId: string;
  lastRev: number;
}

const CHANNEL_NAME = 'agudo-sync-v1';
const CURSOR_KEY = 'sync-cursor';
const LEADER_HB_MS = 4000;
const LEADER_TIMEOUT_MS = 10500;

const cursorStore =
  typeof indexedDB !== 'undefined' ? createStore('agudo-sync-meta-v1', 'cursor') : null;

const tabId =
  typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`;

let running = false;
let isLeader = false;
let sseLive = false;
let bootId = '';
let lastRev = 0;
let lastLeaderHbAt = 0;
let currentLeaderId = '';
let es: EventSource | null = null;
let bc: BroadcastChannel | null = null;
let hbTimer: ReturnType<typeof setInterval> | null = null;
let electionTimer: ReturnType<typeof setInterval> | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let backoffMs = 1000;

async function loadCursor(): Promise<void> {
  if (!cursorStore) return;
  try {
    const saved = await get<CursorState>(CURSOR_KEY, cursorStore);
    if (saved && typeof saved.lastRev === 'number' && typeof saved.bootId === 'string') {
      bootId = saved.bootId;
      lastRev = saved.lastRev;
    }
  } catch {
    // Ignore IDB unavailable
  }
}

function saveCursor(): void {
  if (!cursorStore || !bootId) return;
  void set(CURSOR_KEY, { bootId, lastRev } as CursorState, cursorStore).catch(() => {});
}

function postMain(msg: WorkerToMainMessage): void {
  self.postMessage(msg);
}

function broadcast(payload: Record<string, unknown>): void {
  if (!bc) return;
  try {
    bc.postMessage({ ...payload, from: tabId });
  } catch {
    // Ignore closed channel
  }
}

function emitStatus(): void {
  postMain({
    type: 'status',
    live: sseLive,
    isLeader,
    rev: lastRev,
    bootId,
  });
}

function emitInvalidate(resync: boolean, events: SyncInvalidationEvent[]): void {
  const msg: WorkerToMainMessage = {
    type: 'invalidate',
    resync,
    events,
    rev: lastRev,
    bootId,
  };
  postMain(msg);
  if (isLeader) {
    broadcast({ type: 'sync-invalidate', resync, events, rev: lastRev, bootId });
  }
}

function closeStream(): void {
  if (reconnectTimer !== null) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  if (es) {
    es.close();
    es = null;
  }
  if (sseLive) {
    sseLive = false;
    emitStatus();
    if (isLeader) {
      broadcast({ type: 'leader-status', live: false, rev: lastRev, bootId });
    }
  }
}

function scheduleReconnect(): void {
  if (!running || !isLeader) return;
  if (reconnectTimer !== null) return;
  const delay = backoffMs;
  backoffMs = Math.min(20_000, Math.round(backoffMs * 1.8));
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    if (running && isLeader) {
      openStream();
    }
  }, delay);
}

function openStream(): void {
  if (!running || !isLeader || typeof EventSource === 'undefined') return;
  if (es && es.readyState !== EventSource.CLOSED) return;

  const qs = new URLSearchParams();
  if (lastRev > 0) qs.set('after_rev', String(lastRev));
  if (bootId) qs.set('boot_id', bootId);
  const query = qs.toString();
  const url = `/api/v1/sync/stream${query ? `?${query}` : ''}`;

  const source = new EventSource(url);
  es = source;

  source.onopen = () => {
    backoffMs = 1000;
    sseLive = true;
    emitStatus();
    broadcast({ type: 'leader-status', live: true, rev: lastRev, bootId });
  };

  source.addEventListener('hello', (evt: MessageEvent) => {
    let payload: {
      boot_id?: string;
      rev?: number;
      resync?: boolean;
      missed?: SyncInvalidationEvent[];
    };
    try {
      payload = JSON.parse(evt.data);
    } catch {
      return;
    }
    const prevBoot = bootId;
    if (typeof payload.boot_id === 'string' && payload.boot_id) {
      bootId = payload.boot_id;
    }
    if (typeof payload.rev === 'number' && payload.rev > 0) {
      lastRev = payload.rev;
    }
    saveCursor();
    emitStatus();

    const needsResync = Boolean(payload.resync) || (prevBoot !== '' && prevBoot !== bootId);
    const missed = Array.isArray(payload.missed) ? payload.missed : [];
    if (needsResync || missed.length > 0) {
      emitInvalidate(needsResync, missed);
    }
  });

  source.addEventListener('sync', (evt: MessageEvent) => {
    let ev: SyncInvalidationEvent;
    try {
      ev = JSON.parse(evt.data) as SyncInvalidationEvent;
    } catch {
      return;
    }
    if (!ev || typeof ev.scope !== 'string') return;
    if (typeof ev.boot_id === 'string' && ev.boot_id) bootId = ev.boot_id;
    if (typeof ev.rev === 'number' && ev.rev > lastRev) {
      lastRev = ev.rev;
      saveCursor();
    }
    emitInvalidate(false, [ev]);
  });

  source.onerror = () => {
    if (es === source) {
      source.close();
      es = null;
    }
    sseLive = false;
    emitStatus();
    broadcast({ type: 'leader-status', live: false, rev: lastRev, bootId });
    scheduleReconnect();
  };
}

function becomeLeader(): void {
  if (isLeader || !running) return;
  isLeader = true;
  currentLeaderId = tabId;
  lastLeaderHbAt = Date.now();
  emitStatus();
  broadcast({ type: 'leader-hb', live: sseLive, rev: lastRev, bootId });
  if (hbTimer === null) {
    hbTimer = setInterval(() => {
      if (isLeader && running) {
        lastLeaderHbAt = Date.now();
        broadcast({ type: 'leader-hb', live: sseLive, rev: lastRev, bootId });
      }
    }, LEADER_HB_MS);
  }
  openStream();
}

function stepDownLeader(): void {
  if (!isLeader) return;
  isLeader = false;
  if (hbTimer !== null) {
    clearInterval(hbTimer);
    hbTimer = null;
  }
  closeStream();
  emitStatus();
}

function setupBroadcast(): void {
  if (typeof BroadcastChannel === 'undefined') {
    // No BroadcastChannel -> act as standalone leader directly
    becomeLeader();
    return;
  }
  bc = new BroadcastChannel(CHANNEL_NAME);
  bc.onmessage = (evt: MessageEvent) => {
    const data = evt.data as Record<string, unknown> | null;
    if (!data || data.from === tabId) return;

    const kind = String(data.type || '');
    const sender = String(data.from || '');

    if (kind === 'who-is-leader') {
      if (isLeader && running) {
        broadcast({ type: 'leader-hb', live: sseLive, rev: lastRev, bootId });
      }
      return;
    }

    if (kind === 'leader-hb') {
      // Tie-breaker if two tabs elected simultaneously: lexicographically smaller tabId wins
      if (isLeader && sender < tabId) {
        stepDownLeader();
      }
      if (!isLeader) {
        currentLeaderId = sender;
        lastLeaderHbAt = Date.now();
        const leaderLive = Boolean(data.live);
        const remoteRev = typeof data.rev === 'number' ? data.rev : lastRev;
        const remoteBoot = typeof data.bootId === 'string' ? data.bootId : bootId;
        const changed = leaderLive !== sseLive || remoteRev !== lastRev;
        sseLive = leaderLive;
        if (remoteRev > lastRev) lastRev = remoteRev;
        if (remoteBoot) bootId = remoteBoot;
        if (changed) emitStatus();
      }
      return;
    }

    if (kind === 'leader-status' && !isLeader && sender === currentLeaderId) {
      sseLive = Boolean(data.live);
      emitStatus();
      return;
    }

    if (kind === 'sync-invalidate' && !isLeader) {
      const remoteRev = typeof data.rev === 'number' ? data.rev : lastRev;
      const remoteBoot = typeof data.bootId === 'string' ? data.bootId : bootId;
      if (remoteRev > lastRev) lastRev = remoteRev;
      if (remoteBoot) bootId = remoteBoot;
      postMain({
        type: 'invalidate',
        resync: Boolean(data.resync),
        events: Array.isArray(data.events) ? (data.events as SyncInvalidationEvent[]) : [],
        rev: lastRev,
        bootId,
      });
      return;
    }

    if (kind === 'leader-resign' && sender === currentLeaderId && running) {
      lastLeaderHbAt = 0;
      setTimeout(() => {
        if (running && !isLeader && Date.now() - lastLeaderHbAt > LEADER_TIMEOUT_MS) {
          becomeLeader();
        }
      }, 100 + Math.floor(Math.random() * 250));
    }
  };

  broadcast({ type: 'who-is-leader' });
  // Give an existing leader a brief window to answer before self-electing
  setTimeout(() => {
    if (running && !isLeader && Date.now() - lastLeaderHbAt > LEADER_HB_MS) {
      becomeLeader();
    }
  }, 220 + Math.floor(Math.random() * 180));

  electionTimer = setInterval(() => {
    if (!running || isLeader) return;
    if (Date.now() - lastLeaderHbAt > LEADER_TIMEOUT_MS) {
      becomeLeader();
    }
  }, 3000);
}

async function startWorker(): Promise<void> {
  if (running) return;
  running = true;
  await loadCursor();
  setupBroadcast();
}

function stopWorker(): void {
  running = false;
  if (isLeader) {
    broadcast({ type: 'leader-resign' });
  }
  stepDownLeader();
  if (electionTimer !== null) {
    clearInterval(electionTimer);
    electionTimer = null;
  }
  if (bc) {
    bc.close();
    bc = null;
  }
}

self.onmessage = (evt: MessageEvent<MainToWorkerMessage>) => {
  const msg = evt.data;
  if (!msg || typeof msg.type !== 'string') return;
  if (msg.type === 'start') {
    void startWorker();
  } else if (msg.type === 'stop') {
    stopWorker();
  } else if (msg.type === 'visibility' && msg.hidden === false) {
    if (running && isLeader && (!es || es.readyState === EventSource.CLOSED)) {
      backoffMs = 1000;
      openStream();
    }
  } else if (msg.type === 'ping') {
    emitStatus();
  }
};
