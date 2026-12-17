import { useEffect, useState } from 'react';
import type { QueryClient } from '@tanstack/react-query';
import type { SyncInvalidationEvent, WorkerToMainMessage } from './syncWorker';

export interface SyncBridgeStatus {
  live: boolean;
  isLeader: boolean;
  rev: number;
}

function invalidateForEvents(
  queryClient: QueryClient,
  resync: boolean,
  events: SyncInvalidationEvent[]
): void {
  if (resync) {
    void queryClient.invalidateQueries({
      predicate: (q) => {
        const root = q.queryKey[0];
        return (
          root === 'runs' ||
          root === 'compare' ||
          root === 'league' ||
          root === 'lineage' ||
          root === 'benchmarks' ||
          root === 'alerts' ||
          root === 'alertRules'
        );
      },
    });
    return;
  }

  let invRuns = false;
  let invLineage = false;
  let invBenchmarks = false;
  let invAlerts = false;
  const metricRunIds = new Set<string>();
  const leagueRunIds = new Set<string>();

  for (const ev of events) {
    switch (ev.scope) {
      case 'runs':
        invRuns = true;
        break;
      case 'metrics':
        invRuns = true;
        if (ev.run_id) metricRunIds.add(ev.run_id);
        break;
      case 'league':
        if (ev.run_id) leagueRunIds.add(ev.run_id);
        break;
      case 'lineage':
        invLineage = true;
        break;
      case 'benchmarks':
        invBenchmarks = true;
        invLineage = true;
        break;
      case 'alerts':
        invAlerts = true;
        break;
      default:
        break;
    }
  }

  if (invRuns) {
    void queryClient.invalidateQueries({ queryKey: ['runs'] });
  }
  if (invLineage) {
    void queryClient.invalidateQueries({ queryKey: ['lineage'] });
  }
  if (invBenchmarks) {
    void queryClient.invalidateQueries({ queryKey: ['benchmarks'] });
  }
  if (invAlerts) {
    void queryClient.invalidateQueries({ queryKey: ['alerts'] });
    void queryClient.invalidateQueries({ queryKey: ['alertRules'] });
  }
  if (metricRunIds.size > 0) {
    void queryClient.invalidateQueries({
      predicate: (q) => {
        if (q.queryKey[0] !== 'compare') return false;
        const idsKey = String(q.queryKey[1] || '');
        const ids = idsKey.split(',');
        return ids.some((id) => metricRunIds.has(id));
      },
    });
  }
  if (leagueRunIds.size > 0) {
    void queryClient.invalidateQueries({
      predicate: (q) => {
        if (q.queryKey[0] !== 'league') return false;
        const idsKey = String(q.queryKey[1] || '');
        const ids = idsKey.split(',');
        return ids.some((id) => leagueRunIds.has(id));
      },
    });
  }
}

/**
 * Spawns the dedicated Sync Web Worker when authenticated and routes server-pushed
 * invalidations into TanStack Query. Automatically falls back gracefully if Workers are unavailable.
 */
export function useSyncBridge(queryClient: QueryClient, enabled: boolean): SyncBridgeStatus {
  const [status, setStatus] = useState<SyncBridgeStatus>({
    live: false,
    isLeader: false,
    rev: 0,
  });

  useEffect(() => {
    if (!enabled || typeof Worker === 'undefined') {
      setStatus({ live: false, isLeader: false, rev: 0 });
      return;
    }

    let worker: Worker | null = null;
    try {
      worker = new Worker(new URL('./syncWorker.ts', import.meta.url), { type: 'module' });
    } catch {
      return;
    }

    worker.onmessage = (evt: MessageEvent<WorkerToMainMessage>) => {
      const msg = evt.data;
      if (!msg) return;
      if (msg.type === 'status') {
        setStatus({
          live: Boolean(msg.live),
          isLeader: Boolean(msg.isLeader),
          rev: typeof msg.rev === 'number' ? msg.rev : 0,
        });
      } else if (msg.type === 'invalidate') {
        invalidateForEvents(queryClient, Boolean(msg.resync), msg.events || []);
      }
    };

    worker.postMessage({ type: 'start' });

    const onVis = () => {
      if (!worker) return;
      worker.postMessage({ type: 'visibility', hidden: document.hidden });
      if (!document.hidden) {
        // Gentle ETag-backed revalidation of active views when returning from Safari sleep
        void queryClient.invalidateQueries({ queryKey: ['runs'] });
      }
    };
    const onBeforeUnload = () => {
      worker?.postMessage({ type: 'stop' });
    };

    document.addEventListener('visibilitychange', onVis);
    window.addEventListener('beforeunload', onBeforeUnload);

    return () => {
      document.removeEventListener('visibilitychange', onVis);
      window.removeEventListener('beforeunload', onBeforeUnload);
      worker?.postMessage({ type: 'stop' });
      worker?.terminate();
      worker = null;
    };
  }, [queryClient, enabled]);

  return status;
}
