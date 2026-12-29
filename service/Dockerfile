# Serving image for the frozen credit-scoring artifact.
#
#   docker build -f service/Dockerfile -t loan-default-scorer .
#   docker run -p 8000:8000 loan-default-scorer
#
# The image contains the pinned environment, the source tree and the artifact, so the served
# behaviour is the behaviour that was validated. No preprocessing is reimplemented here: the
# container loads the same single Pipeline the report describes.

FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# System dependencies kept minimal: LightGBM/XGBoost wheels ship their own runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock service/requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.lock && pip install -r requirements.txt

COPY src ./src
COPY artifacts ./artifacts
COPY service ./service

# Run as a non-root user; the artifact is read-only at runtime.
RUN useradd --create-home --uid 10001 scorer && chown -R scorer:scorer /app
USER scorer

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
