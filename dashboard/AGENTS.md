# Dashboard Secrets & Remote GPU Pod Hygiene

- **NEVER copy, sync, or upload `dashboard/.env.local` to any remote GPU host (Vast.ai, RunPod, Colab, etc.).**
  It contains dashboard-only credentials and signing secrets (`AGUDO_UI_TOKEN`, `AGUDO_COOKIE_SECRET`, `AGUDO_MCP_TOKEN`, and legacy `RUNPOD_S3_*`) that remote workers must never receive.
- **ONLY upload the repo-root `.env.vast`** to remote GPU pods (destination `/workspace/.env.vast`, `chmod 600`).
  `.env.vast` is gitignored (`.env.*`) and strictly scoped to the 6 keys required by training/eval workers:
  - `R2_ENDPOINT`
  - `R2_BUCKET`
  - `R2_ACCESS_KEY_ID`
  - `R2_SECRET_ACCESS_KEY`
  - `AGUDO_TELEMETRY_URL`
  - `AGUDO_INGEST_TOKEN`
- **NEVER commit `.env.local` or `.env.vast`**, and never print secret values to logs or chat output.
