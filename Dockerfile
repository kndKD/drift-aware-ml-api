# Drift-Aware ML API — Day 7 image.
#
# Runtime dependencies only (FastAPI + uvicorn + scikit-learn).
# Evidently/pandas from ml-api/requirements.txt are reporting tools
# (~1 GB installed) and the API never imports them to serve
# /drift-report, so they stay out of the image; generate the
# Evidently HTML report outside the container instead.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

COPY ml-api/requirements-runtime.txt ml-api/requirements-runtime.txt
RUN pip install --no-cache-dir -r ml-api/requirements-runtime.txt

COPY ml-api/ ml-api/

# Train both models at build time so /predict, /predict/churn and
# /drift-report reference data work from first boot. Iris is the
# real toy dataset; churn is the labelled synthetic distribution.
# Models are build artefacts here, not committed binaries.
RUN cd ml-api && python train.py && python train_churn.py

# Non-root runtime. The prediction log writes under
# ml-api/models/logs/, so the app user owns the models tree.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app/ml-api/models
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD-SHELL python -c "import os,urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT','8000')}/health\", timeout=3)"

CMD ["sh", "-c", "uvicorn app:app --app-dir ml-api --host 0.0.0.0 --port ${PORT:-8000}"]
