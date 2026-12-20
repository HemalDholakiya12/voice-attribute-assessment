"""POST /analyze — take caller audio, return estimated attributes.

The skeleton wires the request/response and timing; the real work is in audio.py
(decode + quality) and inference.py (your model). It returns the full contract so
the shape is stable even though only the attribute you implement will be populated.

Privacy: the uploaded bytes live only for the duration of the request — do not
persist them. (Document how you guarantee this in your README.)
"""
from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from loguru import logger

from app.audio import (
    AudioDecodeError,
    analyze_audio_metrics,
    compute_vad_probabilities,
    extract_active_speech,
    load_audio,
    warmup_vad,
)
from app.inference import Predictor
from app.models import AnalyzeResponse

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logger.remove()
logger.add(
    sys.stderr,
    level=LOG_LEVEL,
    format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(title="Caller Attribute Inference")
warmup_vad()
predictor = Predictor()
logger.info("Service ready with predictor backend={}", predictor.backend)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(audio: UploadFile = File(...)) -> AnalyzeResponse:
    t0 = time.perf_counter()
    contact_id = str(uuid.uuid4())
    raw = await audio.read()

    try:
        wave, sr = load_audio(raw)
    except AudioDecodeError as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.warning(
            "contact_id={} bytes={} decode_failed={} processing_ms={}",
            contact_id,
            len(raw),
            exc,
            elapsed_ms,
        )
        return AnalyzeResponse(
            contact_id=contact_id,
            processing_ms=elapsed_ms,
            audio_quality="insufficient",
        )

    vad_probs = compute_vad_probabilities(wave, sr)
    metrics = analyze_audio_metrics(wave, sr, vad_probs=vad_probs)
    quality = metrics.quality

    if quality == "insufficient":
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.info(
            "contact_id={} bytes={} quality={} duration={}s active={}s snr={}dB rms={}dBFS clip={} processing_ms={}",
            contact_id,
            len(raw),
            quality,
            metrics.duration_sec,
            metrics.active_speech_sec,
            metrics.snr_db,
            metrics.rms_dbfs,
            metrics.clipping_ratio,
            elapsed_ms,
        )
        return AnalyzeResponse(
            contact_id=contact_id,
            processing_ms=elapsed_ms,
            audio_quality="insufficient",
        )

    speech = extract_active_speech(wave, sr, max_seconds=5.0, vad_probs=vad_probs)

    try:
        attrs = predictor.predict(wave, sr, quality=quality, speech=speech)
    except Exception:
        logger.exception("contact_id={} inference_failed", contact_id)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return AnalyzeResponse(
            contact_id=contact_id,
            processing_ms=elapsed_ms,
            audio_quality="insufficient",
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "contact_id={} bytes={} backend={} gender={}({:.4f}) quality={} duration={}s active={}s snr={}dB rms={}dBFS processing_ms={}",
        contact_id,
        len(raw),
        predictor.backend,
        attrs["gender"].prediction,
        attrs["gender"].confidence,
        quality,
        metrics.duration_sec,
        metrics.active_speech_sec,
        metrics.snr_db,
        metrics.rms_dbfs,
        elapsed_ms,
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=elapsed_ms,
        audio_quality=quality,
    )
