# Runs the Streamlit UI by default (Hugging Face Spaces, Render, Fly.io...).
# For the API instead: docker run ... filings-analyst fastapi run analyst/api.py --port 8000
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    HF_HOME=/app/.cache/huggingface PATH="/app/.venv/bin:$PATH"
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv
WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY . .
# Build the knowledge base and cache the embedding model inside the image,
# so the container starts in seconds and needs no network for them.
RUN python scripts/ingest.py \
 && python -c "from model2vec import StaticModel; StaticModel.from_pretrained('minishlab/potion-retrieval-32M')"

# Run as a non-root user (required by Hugging Face Spaces, good practice anywhere).
RUN useradd -m -u 1000 app && chown -R app /app
USER app

EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')"
CMD ["streamlit", "run", "ui/app.py", "--server.port=7860", "--server.address=0.0.0.0"]
