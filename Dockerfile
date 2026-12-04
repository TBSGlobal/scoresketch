FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY server/requirements.txt server/requirements-song.txt server/
RUN pip install --no-cache-dir -r server/requirements.txt \
 && pip install --no-cache-dir --no-deps basic-pitch==0.4.0 \
 && pip install --no-cache-dir -r server/requirements-song.txt --extra-index-url https://download.pytorch.org/whl/cpu \
 && python -c "from demucs.pretrained import get_model; get_model('htdemucs')"
COPY server server
COPY web web
EXPOSE 8000
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
