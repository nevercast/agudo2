import React from 'react';
import ReactDOM from 'react-dom/client';
import { PersistQueryClientProvider } from '@tanstack/react-query-persist-client';
import { App } from './App';
import {
  PERSISTABLE_ROOT_KEYS,
  QUERY_CACHE_BUSTER,
  QUERY_CACHE_MAX_AGE_MS,
  createAgudoQueryClient,
  queryPersister,
} from './sync/queryClient';
import './styles.css';

const queryClient = createAgudoQueryClient();

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <PersistQueryClientProvider
      client={queryClient}
      persistOptions={{
        persister: queryPersister,
        maxAge: QUERY_CACHE_MAX_AGE_MS,
        buster: QUERY_CACHE_BUSTER,
        dehydrateOptions: {
          shouldDehydrateQuery: (q) =>
            q.state.status === 'success' &&
            typeof q.queryKey[0] === 'string' &&
            PERSISTABLE_ROOT_KEYS.has(q.queryKey[0]),
        },
      }}
    >
      <App />
    </PersistQueryClientProvider>
  </React.StrictMode>
);
