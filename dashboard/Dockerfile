# Self-contained build context: run from dashboard/ directory
# Stage 1: Build React SPA
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

# Stage 2: Slim Python FastAPI + SQLite runtime
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGUDO_DB_PATH=/data/telemetry.sqlite

WORKDIR /app
COPY requirements.txt ./dashboard/requirements.txt
RUN pip install --no-cache-dir -r dashboard/requirements.txt

COPY backend ./dashboard/backend
COPY --from=frontend-builder /app/frontend/dist ./dashboard/frontend/dist

RUN mkdir -p /data
VOLUME ["/data"]
EXPOSE 8787

CMD ["uvicorn", "dashboard.backend.app:app", "--host", "0.0.0.0", "--port", "8787", "--proxy-headers", "--forwarded-allow-ips=*"]
