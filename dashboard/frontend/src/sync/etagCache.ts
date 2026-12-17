import { clear, createStore, del, get, set } from 'idb-keyval';

export interface EtagCacheEntry {
  etag: string;
  data: unknown;
  savedAt: number;
}

const MAX_MEM_ENTRIES = 36;
const memCache = new Map<string, EtagCacheEntry>();
const etagStore =
  typeof indexedDB !== 'undefined' ? createStore('agudo-etag-db-v1', 'etag-entries') : null;

const ETAG_PATH_PREFIXES = [
  '/api/v1/runs',
  '/api/v1/league/compare',
  '/api/v1/lineage',
  '/api/v1/benchmarks',
  '/api/v1/alerts/events',
  '/api/v1/alerts/rules',
];

export function isEtagCacheablePath(path: string): boolean {
  return ETAG_PATH_PREFIXES.some((p) => path === p || path.startsWith(`${p}?`) || path.startsWith(`${p}/`));
}

function setMem(path: string, entry: EtagCacheEntry): void {
  if (memCache.has(path)) {
    memCache.delete(path);
  }
  memCache.set(path, entry);
  while (memCache.size > MAX_MEM_ENTRIES) {
    const oldestKey = memCache.keys().next().value;
    if (oldestKey === undefined) break;
    memCache.delete(oldestKey);
  }
}

export async function getEtagEntry(path: string): Promise<EtagCacheEntry | null> {
  const memHit = memCache.get(path);
  if (memHit) {
    // Refresh LRU order
    setMem(path, memHit);
    return memHit;
  }
  if (!etagStore) return null;
  try {
    const stored = await get<EtagCacheEntry>(path, etagStore);
    if (stored && typeof stored.etag === 'string' && stored.data !== undefined) {
      setMem(path, stored);
      return stored;
    }
  } catch {
    // IndexedDB unavailable (e.g. strict private browsing); fall back to network seamlessly
  }
  return null;
}

export async function putEtagEntry(path: string, etag: string, data: unknown): Promise<void> {
  const entry: EtagCacheEntry = { etag, data, savedAt: Date.now() };
  setMem(path, entry);
  if (!etagStore) return;
  try {
    await set(path, entry, etagStore);
  } catch {
    // Non-fatal quota/private-mode error
  }
}

export async function deleteEtagEntry(path: string): Promise<void> {
  memCache.delete(path);
  if (!etagStore) return;
  try {
    await del(path, etagStore);
  } catch {
    // Ignore
  }
}

export async function clearEtagCache(): Promise<void> {
  memCache.clear();
  if (!etagStore) return;
  try {
    await clear(etagStore);
  } catch {
    // Ignore
  }
}
