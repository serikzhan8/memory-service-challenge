#!/usr/bin/env bash
set -euo pipefail

# Apply migrations against whatever DB is configured. Idempotent — alembic
# upgrade head no-ops when there's nothing to apply.
alembic upgrade head

exec uvicorn memory_service.main:app \
    --host "${MEMORY_HOST:-0.0.0.0}" \
    --port "${MEMORY_PORT:-8080}" \
    --no-access-log
