FROM node:24-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-fund --no-audit
COPY frontend/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

FROM python:3.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
RUN useradd --create-home --uid 1000 app
WORKDIR /app
RUN chown app:app /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PULSEWATCHER_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_NO_CACHE=1
COPY --chown=app:app pyproject.toml uv.lock ./
USER app
RUN uv sync --locked --no-dev
COPY --chown=app:app pulsewatcher/ ./pulsewatcher/
COPY --chown=app:app src/model.py src/cnn_autoencoder.py src/patch_lstm.py ./src/
COPY --chown=app:app artifacts/ ./artifacts/
COPY --chown=app:app app.py ./
COPY --from=frontend --chown=app:app /build/dist /app/frontend/dist
EXPOSE 7860
CMD [".venv/bin/python", "app.py"]
