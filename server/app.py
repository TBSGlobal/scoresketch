"""ScoreSketch API + static web app.

Run:  uvicorn server.app:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import pipeline

log = logging.getLogger("scoresketch")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

MAX_BYTES = int(os.environ.get("SCORESKETCH_MAX_MB", "60")) * 1024 * 1024
MODES = ("auto", "melody", "piano", "song")
WEB = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="ScoreSketch", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("SCORESKETCH_CORS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"ok": True, "modes": list(MODES), "song": pipeline.demucs_available(),
            "max_seconds": pipeline.MAX_SECONDS}


@app.post("/api/transcribe")
def transcribe(file: UploadFile = File(...), mode: str = Form("auto")):
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {', '.join(MODES)}")
    suffix = Path(file.filename or "audio").suffix[:10] or ".bin"
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as out:
            size = 0
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "File too large")
                out.write(chunk)
        log.info("transcribe %s (%d KB) mode=%s", file.filename, size // 1024, mode)
        try:
            result = pipeline.transcribe(path, mode, log=lambda s: log.info("  %s", s))
        except (ValueError, RuntimeError) as e:
            raise HTTPException(422, str(e))
        except Exception as e:  # decoding failures, model errors
            log.exception("transcription failed")
            raise HTTPException(500, f"Transcription failed: {type(e).__name__}")
        log.info("  done in %ss: %s, %d parts", result["seconds"], result["mode"], len(result["parts"]))
        return result
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


@app.on_event("startup")
def warm():
    if os.environ.get("SCORESKETCH_WARM", "1") == "1":
        try:
            pipeline.basic_pitch_model()
        except Exception:
            log.exception("could not load Basic Pitch")


if WEB.is_dir():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")

