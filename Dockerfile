# Training/pipeline image: runs any step in src/steps/
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/tmp/hf-cache

WORKDIR /app

# 1. CPU-only PyTorch first (much smaller than the default GPU build)
ARG TORCH_VERSION=2.15.0
RUN pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

# 2. Pinned libraries (this layer is cached until requirements change)
COPY requirements-pipeline.txt .
RUN pip install -r requirements-pipeline.txt

# 3. Your code (changes most often, so it's copied last)
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-deps .

# 3b. The prepared Banking77 splits (460 KB, seed 42) so hyperparameter-search trials (Katib) do not re-download
#     and re-split the dataset. Pipeline runs ignore this and read their own prepare_data output.
COPY data/processed/ data/processed/

# 4. Run as a non-root user
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /minio /s3 /gcs /tmp/hf-cache \
 && chown -R app:app /app /minio /s3 /gcs /tmp/hf-cache
USER app

CMD ["python", "-c", "import ticket_triage; print('ticket-triage image OK')"]
