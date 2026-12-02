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

# Run as an unprivileged user. The user is created and given /app *before*
# anything is installed, so every later file is written with the right owner.
# (A `chown -R` at the end would copy the whole .venv into a new layer,
# because layers can't modify files from earlier layers: ~600 MB wasted.)
# Chainlit writes its translation files and uploads under /app at startup.
RUN useradd --create-home appuser && chown appuser:appuser /app
USER appuser

# 1) Dependencies only. This layer is cached and rebuilt only when the lock
#    file changes, so editing code doesn't reinstall every package.
#    --locked fails the build if uv.lock is out of date instead of silently
#    resolving new versions; --no-default-groups installs only the app's
#    runtime dependencies, leaving out the dev tools (pytest, ruff) and the
#    ingestion group (PyMuPDF and its onnxruntime/networkx dependencies,
#    only needed to build the index); --no-cache keeps uv's download cache
#    out of the image (Docker's layer cache already covers rebuilds).
COPY --chown=appuser:appuser pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-default-groups --no-install-project --no-cache

# 2) Application code: only what the app needs at runtime. The ingestion
#    script and the PDF are not copied, because the index already lives in
#    Qdrant Cloud.
COPY --chown=appuser:appuser chatbot/ ./chatbot/
COPY --chown=appuser:appuser app.py chainlit.md ./
COPY --chown=appuser:appuser .chainlit/config.toml ./.chainlit/config.toml
COPY --chown=appuser:appuser public/ ./public/

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000

# 0.0.0.0: listen on all interfaces, so traffic forwarded by `docker run -p`
# reaches the app (127.0.0.1 would only accept connections from inside the
# container). --headless: don't try to open a browser inside the container.
CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000", "--headless"]
