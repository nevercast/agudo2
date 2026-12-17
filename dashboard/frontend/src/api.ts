import {
  clearEtagCache,
  deleteEtagEntry,
  getEtagEntry,
  isEtagCacheablePath,
  putEtagEntry,
} from './sync/etagCache';
import type {
  AlertEvent,
  AlertRule,
  AuthStatus,
  BenchmarksResponse,
  BoardMessagesResponse,
  BoardTopicsResponse,
  CompareRunsResponse,
  DevicesResponse,
  LeagueCompareResponse,
  LeagueHistoryCompareResponse,
  LeagueHistoryResponse,
  LeagueResponse,
  LineageResponse,
  ProvisionDeviceResponse,
  RunsResponse,
  ServerSettings,
} from './types';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const method = (init?.method || 'GET').toUpperCase();
  const useEtag = method === 'GET' && isEtagCacheablePath(url);
  const cached = useEtag ? await getEtagEntry(url) : null;

  const headers: Record<string, string> = {
    ...(method !== 'GET' ? { 'Content-Type': 'application/json' } : {}),
    ...((init?.headers as Record<string, string> | undefined) ?? {}),
  };
  if (cached?.etag) {
    headers['If-None-Match'] = cached.etag;
  }

  const res = await fetch(url, {
    cache: useEtag ? 'no-cache' : 'no-store',
    credentials: 'same-origin',
    ...init,
    headers,
  });

  if (res.status === 304 && cached) {
    return cached.data as T;
  }

  if (!res.ok) {
    if (res.status === 401 && useEtag) {
      void deleteEtagEntry(url);
    }
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body && typeof body.detail === 'string') {
        msg = body.detail;
      }
    } catch {
      // ignore non-JSON body
    }
    const err = new Error(msg) as Error & { status?: number };
    err.status = res.status;
    throw err;
  }

  const data = (await res.json()) as T;
  if (useEtag) {
    const etag = res.headers.get('etag');
    if (etag) {
      void putEtagEntry(url, etag, data);
    }
  }
  return data;
}

function qs(params: Record<string, string | number | boolean | undefined | null>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') {
      sp.set(k, String(v));
    }
  }
  const s = sp.toString();
  return s ? `?${s}` : '';
}

export const api = {
  getAuthStatus(): Promise<AuthStatus> {
    return requestJson('/api/v1/auth/status');
  },
  login(passphrase: string): Promise<{ ok: boolean; authenticated: boolean }> {
    return requestJson('/api/v1/auth/login', {
      method: 'POST',
      body: JSON.stringify({ passphrase }),
    });
  },
  async logout(): Promise<{ ok: boolean }> {
    const res = await requestJson<{ ok: boolean }>('/api/v1/auth/logout', { method: 'POST' });
    await clearEtagCache();
    return res;
  },
  listRuns(includeScratch = false): Promise<RunsResponse> {
    return requestJson(`/api/v1/runs${qs({ include_scratch: includeScratch })}`);
  },
  updateRunMeta(runId: string, payload: Record<string, unknown>): Promise<{ ok: boolean }> {
    return requestJson(`/api/v1/runs/${encodeURIComponent(runId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    });
  },
  compareRuns(runIds: string[], maxPoints = 1000): Promise<CompareRunsResponse> {
    return requestJson(`/api/v1/runs/compare${qs({ run_ids: runIds.join(','), max_points: maxPoints })}`);
  },
  getLeague(runId: string): Promise<LeagueResponse> {
    return requestJson(`/api/v1/runs/${encodeURIComponent(runId)}/league`);
  },
  compareLeague(runIds: string[]): Promise<LeagueCompareResponse> {
    return requestJson(`/api/v1/league/compare${qs({ run_ids: runIds.join(',') })}`);
  },
  getLeagueHistory(runId: string, entryId: string): Promise<LeagueHistoryResponse> {
    return requestJson(
      `/api/v1/runs/${encodeURIComponent(runId)}/league/history${qs({ entry_id: entryId })}`
    );
  },
  compareLeagueHistory(runIds: string[], entryId: string): Promise<LeagueHistoryCompareResponse> {
    return requestJson(
      `/api/v1/league/history/compare${qs({ run_ids: runIds.join(','), entry_id: entryId })}`
    );
  },
  getLineage(includeScratch = false, mode = '1v1'): Promise<LineageResponse> {
    return requestJson(`/api/v1/lineage${qs({ include_scratch: includeScratch, mode })}`);
  },
  getBenchmarks(params: {
    mode?: string;
    suiteId?: string;
    runIds?: string[];
    policyHashes?: string[];
  }): Promise<BenchmarksResponse> {
    return requestJson(
      `/api/v1/benchmarks${qs({
        mode: params.mode ?? '1v1',
        suite_id: params.suiteId || undefined,
        run_ids: params.runIds && params.runIds.length ? params.runIds.join(',') : undefined,
        policy_hashes:
          params.policyHashes && params.policyHashes.length
            ? params.policyHashes.join(',')
            : undefined,
      })}`
    );
  },
  listAlertRules(): Promise<{ rules: AlertRule[] }> {
    return requestJson('/api/v1/alerts/rules');
  },
  createAlertRule(payload: Record<string, unknown>): Promise<AlertRule> {
    return requestJson('/api/v1/alerts/rules', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },
  updateAlertRule(ruleId: number, payload: Record<string, unknown>): Promise<AlertRule> {
    return requestJson(`/api/v1/alerts/rules/${ruleId}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
  },
  deleteAlertRule(ruleId: number): Promise<{ ok: boolean }> {
    return requestJson(`/api/v1/alerts/rules/${ruleId}`, { method: 'DELETE' });
  },
  listAlertEvents(unacknowledgedOnly = false): Promise<{ unread_count: number; events: AlertEvent[] }> {
    return requestJson(`/api/v1/alerts/events${qs({ unacknowledged_only: unacknowledgedOnly })}`);
  },
  ackAlertEvent(eventId: number): Promise<{ ok: boolean }> {
    return requestJson(`/api/v1/alerts/events/${eventId}/ack`, { method: 'POST' });
  },
  ackAllAlerts(): Promise<{ ok: boolean }> {
    return requestJson('/api/v1/alerts/events/ack-all', { method: 'POST' });
  },
  testWebhook(webhookUrl?: string): Promise<{ ok: boolean; status_code: number | null; error: string | null }> {
    return requestJson('/api/v1/alerts/test-webhook', {
      method: 'POST',
      body: JSON.stringify({ webhook_url: webhookUrl ?? '' }),
    });
  },
  getSettings(): Promise<ServerSettings> {
    return requestJson('/api/v1/settings');
  },
  saveSettings(payload: Record<string, unknown>): Promise<ServerSettings> {
    return requestJson('/api/v1/settings', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },
  listDevices(includeRevoked = true): Promise<DevicesResponse> {
    return requestJson(`/api/v1/devices${qs({ include_revoked: includeRevoked })}`);
  },
  provisionDevice(deviceName: string): Promise<ProvisionDeviceResponse> {
    return requestJson('/api/v1/devices', {
      method: 'POST',
      body: JSON.stringify({ device_name: deviceName }),
    });
  },
  revokeDevice(deviceId: string): Promise<{ ok: boolean; device_id: string; revoked_at: string }> {
    return requestJson(`/api/v1/devices/${encodeURIComponent(deviceId)}/revoke`, {
      method: 'POST',
    });
  },
  listBoardTopics(params?: { search?: string; limit?: number; offset?: number }): Promise<BoardTopicsResponse> {
    return requestJson(
      `/api/v1/board/topics${qs({
        search: params?.search,
        limit: params?.limit ?? 50,
        offset: params?.offset ?? 0,
      })}`
    );
  },
  readBoardMessages(params: {
    topic: string;
    beforeSeq?: number;
    afterSeq?: number;
    limit?: number;
    order?: 'asc' | 'desc';
  }): Promise<BoardMessagesResponse> {
    if (params.topic === '*') {
      return requestJson(
        `/api/v1/board/messages/all${qs({
          before_id: params.beforeSeq,
          after_id: params.afterSeq,
          limit: params.limit ?? 25,
          order: params.order ?? 'desc',
        })}`
      );
    }
    return requestJson(
      `/api/v1/board/messages${qs({
        topic: params.topic,
        before_seq: params.beforeSeq,
        after_seq: params.afterSeq,
        limit: params.limit ?? 25,
        order: params.order ?? 'desc',
      })}`
    );
  },
  postBoardMessage(payload: {
    topic: string;
    message: string;
    reply_to_id?: number;
    metadata?: Record<string, unknown>;
  }): Promise<{ ok: boolean; message: BoardMessagesResponse['messages'][number] }> {
    return requestJson('/api/v1/board/messages', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },
};
