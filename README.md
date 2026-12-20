# Caller Attribute Inference — Gender (`POST /analyze`)

Real-time voice attribute inference service implementing **caller gender** (`male | female | unknown`) with confidence calibration, audio quality gating, a minimal record/upload UI, and containerized deployment.

---

## Approach & Architecture

### 1. In-Memory Audio Ingestion, Silero VAD & Quality Assessment (`app/audio.py`)
- **Format-agnostic decoding:** Uploaded bytes (WAV, MP3, WebM/Opus, OGG, M4A, etc.) are piped into `ffmpeg` via `stdin`/`stdout` (`-ac 1 -ar 16000 -f f32le`) with a 15 MB payload guard, 30s decode cap, and 5s timeout.
- **Zero disk persistence (Privacy / PII):** Instead of Starlette's `UploadFile` (which defaults to `SpooledTemporaryFile(max_size=1MB)` and spills uploads > 1 MB to disk), `POST /analyze` streams the `multipart/form-data` payload directly into an in-memory `bytearray` capped at `15 MB` via `python_multipart.MultipartParser`, pipes it through `ffmpeg` in RAM, and releases it when the request finishes. No temp files are ever created on disk.
- **Neural VAD + Quality gating (`good | degraded | insufficient`):**
  - Uses **Silero VAD v5 ONNX** (`onnx-community/silero-vad`, ~2.2 MB) over 32 ms chunks to separate speech from background noise and compute empirical SNR (`75th-pct` speech power minus median non-speech noise power), active speech duration, RMS dBFS, and clipping ratio.
  - **`insufficient`** if duration `< 0.5s`, active speech `< 0.5s`, overall level `< -50 dBFS`, SNR `< 2.0 dB`, clipping `> 10%`, or decode fails — short-circuits inference and returns `"unknown"` (`confidence: 0.0`) without throwing HTTP 500.
  - **`degraded`** if active speech `< 1.5s`, overall level `< -38 dBFS`, SNR `< 14 dB`, or clipping `> 1%`.
- **Active-speech trimming:** Bridges pauses `<= 320 ms` around Silero speech regions (preserving natural cadence and phase continuity) and caps inference at 5.0 seconds of active speech.

### 2. Inference Comparison: Acoustic vs. Neural vs. Hybrid (`app/inference.py`)
All three backends are implemented behind a unified `Predictor` interface (configurable via `PREDICTOR_BACKEND=hybrid|neural|acoustic`, defaulting to **`hybrid`**):

| Backend | Method | End-to-End Latency (4–5s clip, CPU) | Strengths / Tradeoffs |
| :--- | :--- | :--- | :--- |
| **`acoustic`** | High-pass (65 Hz) + normalized autocorrelation `F0` pitch + spectral centroid/tilt | **~44–49 ms** | Zero external weights; weak in the 155–185 Hz vocal overlap zone. |
| **`neural`** | Quantized ECAPA-TDNN (`C=1024`) ONNX (`Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2`, ~16 MB, VoxCeleb2) | **~45–75 ms** | Multi-condition VoxCeleb2 speaker embeddings with internal log-mel filterbanks; strongly noise-resilient and lightweight. |
| **`hybrid` (Default)** | Combines ECAPA-TDNN ONNX (`0.85` / `0.78` weight) with acoustic `F0`/spectral probability + disagreement & quality dampening | **~70–110 ms** | Retains ECAPA-TDNN noise accuracy while calibrating confidence under degraded SNR or cross-signal disagreement, and falls back to `acoustic` if weights fail to load. |

- **Confidence calibration:** Applies temperature scaling (`T = 1.25`) to neural logits, pulls confidence toward `0.5` when `audio_quality == "degraded"` or when neural and acoustic predictions strongly disagree, and returns `"unknown"` if final confidence `< 0.58`.
- **Cold-start elimination:** `Predictor` loads and warms up the ONNX `InferenceSession` once at startup.

---

## API & UI

- **`GET /`** — Minimal web UI (`app/static/index.html`) supporting **microphone recording** (`MediaRecorder` -> `WebM/Opus`) and **file upload**, displaying predicted gender, confidence bar, `audio_quality` badge, and latency.
- **`GET /healthz`** — Health probe (`{"ok": true}`).
- **`POST /analyze`** — Multipart upload under field `audio`:

```json
{
  "contact_id": "uuid",
  "gender":      { "prediction": "male|female|unknown", "confidence": 0.9346 },
  "age_bracket": { "prediction": "unknown", "confidence": 0.0 },
  "language":    { "prediction": "unknown", "confidence": 0.0 },
  "processing_ms": 124,
  "audio_quality": "good"
}
```

---

## Running Locally

Requires Python 3.12+ and `ffmpeg`.

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload       # open http://localhost:8000
```

Run tests:

```bash
pytest -v
```

Switch backend if desired:

```bash
PREDICTOR_BACKEND=acoustic uvicorn app.main:app
```

## Running with Docker Compose

`Dockerfile` installs `ffmpeg`, Python dependencies, and pre-downloads the public quantized ONNX weights (~95 MB) at build time:

```bash
docker compose up --build
```
