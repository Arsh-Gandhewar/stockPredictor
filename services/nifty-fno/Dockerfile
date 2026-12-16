FROM python:3.12-slim

WORKDIR /app

# libgomp1 is required by LightGBM and XGBoost shared libraries on Debian/Ubuntu
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY config ./config
COPY src ./src
RUN pip install --no-cache-dir -e . --no-deps --no-build-isolation

ENV PYTHONUNBUFFERED=1
ENV DEMO_MODE=true
ENV PORT=8000

EXPOSE 8000

CMD ["sh", "-c", "uvicorn nifty_fno.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
