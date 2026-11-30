# Runtime image for the iPhone User Guide RAG chatbot.
# Build:  docker build -t iphone-guide-rag .
# Run:    docker run --rm -p 8000:8000 --env-file .env iphone-guide-rag

# Must match .python-version / requires-python in pyproject.toml.
FROM python:3.13-slim

# uv from Astral's official image, pinned so builds are reproducible.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# 1) Dependencies only. This layer is cached and rebuilt only when the lock
#    file changes, so editing code doesn't reinstall every package.
#    --locked fails the build if uv.lock is out of date instead of silently
#    resolving new versions; --no-dev leaves out tools like ruff.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project

# 2) Application code: only what the app needs at runtime. The ingestion
#    script and the PDF are not copied, because the index already lives in
#    Qdrant Cloud.
COPY chatbot/ ./chatbot/
COPY app.py chainlit.md ./
COPY .chainlit/config.toml ./.chainlit/config.toml

# Run as an unprivileged user. Chainlit writes its translation files and
# uploads under /app at startup, so the user must own the folder.
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000

# 0.0.0.0: listen on all interfaces, so traffic forwarded by `docker run -p`
# reaches the app (127.0.0.1 would only accept connections from inside the
# container). --headless: don't try to open a browser inside the container.
CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000", "--headless"]
