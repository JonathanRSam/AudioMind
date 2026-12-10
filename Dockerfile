FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend ./backend
COPY samples ./samples
COPY frontend/dist ./frontend/dist
ENV MALLOC_ARENA_MAX=2 AUDIOMIND_PARALLEL_TASKS=1 PYTHONPATH=/app/backend AUDIOMIND_HOST=0.0.0.0 AUDIOMIND_DATA_DIR=/data AUDIOMIND_EMBEDDINGS=hash
VOLUME /data
EXPOSE 8000
CMD ["sh", "-c", "python -m uvicorn audiomind.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
