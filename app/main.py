"""POST /analyze — take caller audio, return estimated attributes.

The skeleton wires the request/response and timing; the real work is in audio.py
(decode + quality) and inference.py (your model). It returns the full contract so
the shape is stable even though only the attribute you implement will be populated.

Privacy: the uploaded bytes live strictly in RAM (up to 15 MB, never spooled to
SpooledTemporaryFile on disk) and are freed when the request completes.
"""
from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from loguru import logger
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.concurrency import run_in_threadpool

from app.audio import (
    MAX_AUDIO_BYTES,
    AudioDecodeError,
    AudioQualityMetrics,
    analyze_audio_metrics,
    compute_vad_probabilities,
    extract_active_speech,
    load_audio,
    warmup_vad,
)
from app.inference import Predictor
from app.models import AnalyzeResponse, Attribute, LanguageAttribute

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logger.remove()
logger.add(
    sys.stderr,
    level=LOG_LEVEL,
    format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
MAX_NON_AUDIO_FIELD_BYTES = 64 * 1024

app = FastAPI(title="Caller Attribute Inference")
warmup_vad()
predictor = Predictor()
logger.info("Service ready with predictor backend={}", predictor.backend)


async def _read_multipart_audio(
    request: Request,
    field_name: str = "audio",
    max_bytes: int = MAX_AUDIO_BYTES,
) -> bytes:
    """Parse multipart/form-data directly into RAM (up to `max_bytes`, never spooling to disk)."""
    content_type = request.headers.get("content-type", "")
    media_type, params = parse_options_header(content_type)
    if media_type.lower() != b"multipart/form-data" or b"boundary" not in params:
        raise AudioDecodeError("Expected multipart/form-data upload with boundary.")

    boundary = params[b"boundary"]
    audio_buf = bytearray()
    header_name = bytearray()
    header_value = bytearray()
    content_disposition = b""
    in_target_part = False
    found_target = False
    other_part_bytes = 0

    def on_part_begin() -> None:
        nonlocal content_disposition, in_target_part, other_part_bytes
        header_name.clear()
        header_value.clear()
        content_disposition = b""
        in_target_part = False
        other_part_bytes = 0

    def on_header_field(data: bytes, start: int, end: int) -> None:
        header_name.extend(data[start:end])

    def on_header_value(data: bytes, start: int, end: int) -> None:
        header_value.extend(data[start:end])

    def on_header_end() -> None:
        nonlocal content_disposition
        if bytes(header_name).lower() == b"content-disposition":
            content_disposition = bytes(header_value)
        header_name.clear()
        header_value.clear()

    def on_headers_finished() -> None:
        nonlocal in_target_part, found_target, other_part_bytes
        _, options = parse_options_header(content_disposition)
        part_name = options.get(b"name", b"").decode("utf-8", errors="replace")
        if part_name == field_name and not found_target:
            in_target_part = True
            found_target = True
        else:
            in_target_part = False
            other_part_bytes = 0

    def on_part_data(data: bytes, start: int, end: int) -> None:
        nonlocal other_part_bytes
        chunk_len = end - start
        if in_target_part:
            if len(audio_buf) + chunk_len > max_bytes:
                raise AudioDecodeError(
                    f"Audio payload exceeds maximum allowed size ({max_bytes} bytes)."
                )
            audio_buf.extend(data[start:end])
        else:
            other_part_bytes += chunk_len
            if other_part_bytes > MAX_NON_AUDIO_FIELD_BYTES:
                raise AudioDecodeError("Non-audio form field exceeds maximum allowed size.")

    def on_part_end() -> None:
        nonlocal in_target_part
        in_target_part = False

    parser = MultipartParser(
        boundary,
        {
            "on_part_begin": on_part_begin,
            "on_header_field": on_header_field,
            "on_header_value": on_header_value,
            "on_header_end": on_header_end,
            "on_headers_finished": on_headers_finished,
            "on_part_data": on_part_data,
            "on_part_end": on_part_end,
        },
    )

    try:
        async for chunk in request.stream():
            if chunk:
                parser.write(chunk)
        parser.finalize()
    except MultipartParseError as exc:
        raise AudioDecodeError(f"Malformed multipart payload: {exc}") from exc

    if not found_target:
        raise AudioDecodeError(f"Missing '{field_name}' form field.")

    return bytes(audio_buf)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


def _analyze_sync(
    raw: bytes,
    contact_id: str,
) -> tuple[dict[str, Attribute], AudioQualityMetrics, int]:
    """Run decode, VAD, quality gating, and inference in a worker thread."""
    t0 = time.perf_counter()
    wave, sr = load_audio(raw)
    vad_probs = compute_vad_probabilities(wave, sr)
    metrics = analyze_audio_metrics(wave, sr, vad_probs=vad_probs)

    if metrics.quality == "insufficient":
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.info(
            "contact_id={} bytes={} quality={} duration={}s active={}s snr={}dB rms={}dBFS clip={} processing_ms={}",
            contact_id,
            len(raw),
            metrics.quality,
            metrics.duration_sec,
            metrics.active_speech_sec,
            metrics.snr_db,
            metrics.rms_dbfs,
            metrics.clipping_ratio,
            elapsed_ms,
        )
        return (
            {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": LanguageAttribute(),
            },
            metrics,
            elapsed_ms,
        )

    speech = extract_active_speech(wave, sr, max_seconds=5.0, vad_probs=vad_probs)
    attrs = predictor.predict(wave, sr, quality=metrics.quality, speech=speech)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "contact_id={} bytes={} backend={} gender={}({:.4f}) language={}({:.4f}) quality={} duration={}s active={}s snr={}dB rms={}dBFS processing_ms={}",
        contact_id,
        len(raw),
        predictor.backend,
        attrs["gender"].prediction,
        attrs["gender"].confidence,
        attrs["language"].prediction,
        attrs["language"].confidence,
        metrics.quality,
        metrics.duration_sec,
        metrics.active_speech_sec,
        metrics.snr_db,
        metrics.rms_dbfs,
        elapsed_ms,
    )
    return attrs, metrics, elapsed_ms


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["audio"],
                        "properties": {
                            "audio": {"type": "string", "format": "binary"}
                        },
                    }
                }
            },
        }
    },
)
async def analyze(request: Request) -> AnalyzeResponse:
    contact_id = str(uuid.uuid4())
    raw_len = 0
    t_proc_start: float | None = None

    try:
        raw = await _read_multipart_audio(request)
        raw_len = len(raw)
        t_proc_start = time.perf_counter()
        attrs, metrics, elapsed_ms = await run_in_threadpool(_analyze_sync, raw, contact_id)
    except AudioDecodeError as exc:
        elapsed_ms = int((time.perf_counter() - t_proc_start) * 1000) if t_proc_start is not None else 0
        logger.warning(
            "contact_id={} bytes={} decode_failed={} processing_ms={}",
            contact_id,
            raw_len,
            exc,
            elapsed_ms,
        )
        return AnalyzeResponse(
            contact_id=contact_id,
            processing_ms=elapsed_ms,
            audio_quality="insufficient",
        )
    except Exception:
        logger.exception("contact_id={} inference_failed", contact_id)
        elapsed_ms = int((time.perf_counter() - t_proc_start) * 1000) if t_proc_start is not None else 0
        return AnalyzeResponse(
            contact_id=contact_id,
            processing_ms=elapsed_ms,
            audio_quality="insufficient",
        )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=elapsed_ms,
        audio_quality=metrics.quality,
    )
