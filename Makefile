# Thin wrapper around run.sh so `make all` and `bash run.sh all` do the same thing.
.PHONY: all data ingest features dbt train evaluate app docker-build docker-all docker-app

all data ingest features dbt train evaluate app:
	bash run.sh $@

docker-build:
	docker build -t frauddetection .

# Mounts ./data (raw CSVs + outputs), ./reports and your Kaggle token.
docker-all: docker-build
	docker run --rm \
		-v "$(CURDIR)/data:/app/data" \
		-v "$(CURDIR)/reports:/app/reports" \
		-v "$(CURDIR)/artifacts:/app/artifacts" \
		-v "$(HOME)/.kaggle:/root/.kaggle:ro" \
		frauddetection bash run.sh all

docker-app:
	docker run --rm -p 8501:8501 -e APP_ADDRESS=0.0.0.0 \
		-v "$(CURDIR)/data:/app/data" -v "$(CURDIR)/artifacts:/app/artifacts" \
		frauddetection bash run.sh app
