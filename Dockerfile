FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
# Model caches live inside the image and must be readable by a non-root user
# (Hugging Face Spaces run containers as uid 1000).
ENV TORCH_HOME=/app/.cache/torch \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/mpl \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY server/requirements.txt server/requirements-song.txt server/
RUN pip install --no-cache-dir -r server/requirements.txt \
 && pip install --no-cache-dir --no-deps basic-pitch==0.4.0 \
 && pip install --no-cache-dir -r server/requirements-song.txt --extra-index-url https://download.pytorch.org/whl/cpu \
 && python -c "from demucs.pretrained import get_model; get_model('htdemucs')" \
 && chmod -R a+rX /app/.cache
COPY server server
COPY web web
EXPOSE 8000
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
