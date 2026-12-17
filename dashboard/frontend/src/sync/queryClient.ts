import { QueryClient } from '@tanstack/react-query';
import { createAsyncStoragePersister } from '@tanstack/query-async-storage-persister';
import { clear, createStore, del, get, set } from 'idb-keyval';

export const QUERY_CACHE_BUSTER = 'agudo-v2-sync-1';
export const QUERY_CACHE_MAX_AGE_MS = 24 * 60 * 60 * 1000; // 24 hours

const rqStore =
  typeof indexedDB !== 'undefined' ? createStore('agudo-rq-db-v1', 'rq-state') : null;

const asyncStorage = {
  getItem: async (key: string): Promise<string | null> => {
    if (!rqStore) return null;
    try {
      const val = await get<string>(key, rqStore);
      return typeof val === 'string' ? val : null;
    } catch {
      return null;
    }
  },
  setItem: async (key: string, value: string): Promise<void> => {
    if (!rqStore) return;
    try {
      await set(key, value, rqStore);
    } catch {
      // Ignore quota / Safari private mode errors
    }
  },
  removeItem: async (key: string): Promise<void> => {
    if (!rqStore) return;
    try {
      await del(key, rqStore);
    } catch {
      // Ignore
    }
  },
};

export const queryPersister = createAsyncStoragePersister({
  storage: asyncStorage,
  key: 'AGUDO_QUERY_CACHE_V1',
  throttleTime: 1000,
});

export const PERSISTABLE_ROOT_KEYS = new Set([
  'runs',
  'compare',
  'league',
  'lineage',
  'benchmarks',
  'alerts',
  'alertRules',
]);

export function createAgudoQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 15_000,
        gcTime: QUERY_CACHE_MAX_AGE_MS,
        refetchOnWindowFocus: false,
        refetchOnReconnect: true,
        retry: (failureCount, err) => {
          const status = (err as Error & { status?: number })?.status;
          if (status === 401 || status === 403 || status === 404 || status === 422) {
            return false;
          }
          return failureCount < 1;
        },
      },
    },
  });
}

export async function clearPersistedQueryCache(): Promise<void> {
  if (!rqStore) return;
  try {
    await clear(rqStore);
  } catch {
    // Ignore
  }
}
