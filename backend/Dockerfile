# Backend VisionInspect AI (FastAPI + LangGraph)
FROM python:3.11-slim

# INSTALL_ML=true installe YOLO (ultralytics) et sentence-transformers (torch CPU, image ~2 Go)
ARG INSTALL_ML=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Bibliothèques système : OpenCV (glib), PDF (cairo pour xhtml2pdf, pango pour WeasyPrint)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libcairo2 libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz0b fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY app ./app
RUN pip install ".[pdf]" \
    && if [ "$INSTALL_ML" = "true" ]; then \
         pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[ml]"; \
       fi

COPY config ./config
COPY scripts ./scripts
COPY data/docs ./data/docs
COPY data/samples ./data/samples
COPY models ./models

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data/var \
    && chown -R app:app /app/data
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
