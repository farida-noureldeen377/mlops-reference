# syntax=docker/dockerfile:1.7
# ---------- builder ----------
FROM python:3.11.10-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
# Copy ONLY the dependency manifest first to keep this layer cacheable across
# src edits, then install the pinned runtime deps straight from pyproject.toml
# so the image can never drift from the project's single pin source-of-truth.
COPY pyproject.toml ./
# Extract the pinned [project].dependencies and install them — no package build,
# no duplication of version strings. The project's own code is mounted in via
# PYTHONPATH=/app + COPY src in the runtime stage.
RUN python -c "import tomllib, pathlib; print('\n'.join(tomllib.loads(pathlib.Path('pyproject.toml').read_text('utf-8'))['project']['dependencies']))" > /tmp/requirements.txt \
 && pip install --user --no-cache-dir --requirement /tmp/requirements.txt

# ---------- runtime ----------
FROM python:3.11.10-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/home/app/.local/bin:${PATH}" PYTHONPATH=/app
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder --chown=app:app /root/.local /home/app/.local
# Copy ONLY source and configs. NEVER copy models/ — mounted at runtime.
COPY --chown=app:app src ./src
COPY --chown=app:app configs ./configs
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request, sys; r=urllib.request.urlopen('http://localhost:8000/health', timeout=2); sys.exit(0 if r.status==200 else 1)"
CMD ["python", "-m", "src.serving", "--config", "configs/serving.yaml"]
