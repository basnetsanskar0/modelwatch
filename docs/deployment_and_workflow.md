# Deployment & Development Workflow

## Option 1: Docker Compose (PostgreSQL + Redis + Celery + FastAPI + React)
```bash
cp .env.example .env
docker compose up --build
```
- Frontend Dashboard: `http://localhost:3000`
- Backend API & OpenAPI Docs: `http://localhost:8000/docs`
- PostgreSQL: `localhost:5432`
- Redis: `localhost:6379`

## Option 2: Zero-Dependency Local Development (Windows / macOS / Linux)
When `DATABASE_URL` points to SQLite and `CELERY_EAGER=true` (the default in `.env.example`), ModelWatch runs locally with no external services required:

```bash
# 1. Backend
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload --port 8000

# 2. Frontend (separate terminal)
cd frontend
npm install
npm run dev
```

On Windows PowerShell, you can also run `./scripts/start_local.ps1` after installing dependencies.

## Security Boundaries
- Never commit `.env` files or real credentials.
- Configure `API_KEYS` and `SECRET_KEY` through environment variables or a secret manager.
- **Important Notice:** A local demonstration deployment is not equivalent to a fully hardened, multi-tenant production service. Production deployments should add TLS termination, network isolation, SSO/RBAC, per-tenant database scoping, automated dependency scanning, and encrypted object storage.

## Running Tests & Linting
```bash
# Backend unit, statistical, API, SHAP, simulator, and SDK tests
cd backend && python -m pytest -v
ruff check app tests

# Frontend unit & component tests + TypeScript production build
cd frontend && npm test && npm run build
```
