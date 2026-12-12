# Reproducible environment: Java 17 + Spark (via pyspark) + dbt-duckdb + model stack.
#   docker build -t frauddetection .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" \
#     -v "$PWD/artifacts:/app/artifacts" -v "$HOME/.kaggle:/root/.kaggle:ro" frauddetection
FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless make procps \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8501
CMD ["bash", "run.sh", "all"]
