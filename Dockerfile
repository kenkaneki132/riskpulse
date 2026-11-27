FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RISKPULSE_REGISTRY=/app/models

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY riskpulse ./riskpulse
COPY scripts ./scripts
COPY static ./static

# Ship with a first production model trained on normal traffic; retrains land in the same registry (a volume in compose).
RUN python -m riskpulse.pipeline --n 40000 --seed 1 --registry /app/models

RUN useradd --create-home --uid 10001 riskpulse && chown -R riskpulse /app
USER riskpulse

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "riskpulse.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
