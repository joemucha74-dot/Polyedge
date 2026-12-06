# PolyEdge (Stage 25E)

Backend API, intelligence modules, database migrations, test suite, and frontend entrypoints for PolyEdge Stage 25E.

## Repository Layout

- `index.html` & `PolyEdge-Stage-25E.html` — Frontend entrypoints
- `docker-compose.yml` — Service and container orchestration
- `backend/`
  - `app/` — FastAPI/Python application modules, runtime, worker, and intelligence engines
  - `migrations/` — PostgreSQL migration scripts (`019`–`021`)
  - `tests/` — Backend test suite (`pytest`)
  - `Dockerfile` — Container build definition for the backend
  - `requirements.txt` — Python dependencies
  - `.env.example` — Environment variable template

## Setup & Run

1. Copy `backend/.env.example` to `backend/.env` and configure environment variables.
2. Start services from the repository root:

```bash
docker compose up --build
```
