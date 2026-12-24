# RemitRoute API: routing engine + trained models + FastAPI.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[api]"
COPY data/fx ./data/fx
COPY data/rpw ./data/rpw
COPY models ./models
COPY web ./web

RUN useradd --create-home app && mkdir -p var && chown app var
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT', 8000))"
# hosts such as Render set PORT; WORKERS can go up on a bigger machine
CMD ["sh", "-c", "exec uvicorn remitroute.service:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WORKERS:-1}"]
