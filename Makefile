.PHONY: dev-backend dev-frontend test test-backend test-frontend docker-up docker-down migrate

dev-backend:
	cd backend && uvicorn app.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

migrate:
	cd backend && alembic upgrade head

test-backend:
	cd backend && python -m pytest -v

test-frontend:
	cd frontend && npm test

test: test-backend test-frontend

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v
