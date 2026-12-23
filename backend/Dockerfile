FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      "fastapi>=0.115,<1.0" \
      "uvicorn[standard]>=0.30,<1.0" \
      "pydantic>=2.9,<3.0" \
      "pydantic-settings>=2.5,<3.0" \
      "sqlalchemy>=2.0.35,<3.0" \
      "alembic>=1.13,<2.0" \
      "psycopg[binary]>=3.2,<4.0" \
      "python-multipart>=0.0.12" \
      "httpx>=0.27,<1.0" \
      "redis>=5.1,<6.0" \
      "celery>=5.4,<6.0" \
      "numpy>=1.26.4,<2.1" \
      "pandas>=2.2.2,<2.3" \
      "pyarrow>=17.0,<19.0" \
      "scipy>=1.13,<1.15" \
      "scikit-learn>=1.5.1,<1.6" \
      "joblib>=1.4.2" \
      "shap>=0.46,<0.48" \
      "mlflow-skinny>=2.16,<2.20"

COPY backend /app/backend
COPY simulator /app/simulator
COPY sdk /app/sdk

WORKDIR /app/backend
ENV PYTHONPATH=/app:/app/backend

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
