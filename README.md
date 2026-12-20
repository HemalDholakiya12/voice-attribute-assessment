# Caller Attribute Inference — Gender & Language (`POST /analyze`)

Real-time, privacy-preserving voice attribute inference service implementing **caller gender** (`male | female | unknown`) and **spoken language** (ISO 639-1 code + full `name`, e.g. `"hi"` / `"Hindi"`, or `"unknown"`) with pure ONNX Runtime CPU inference (no PyTorch), confidence calibration, audio quality gating, a minimal record/upload UI, and offline containerized deployment.

---

## Approach & Architecture

### 1. In-Memory Audio Ingestion, Silero VAD & Quality Assessment (`app/audio.py`)
- **Format-agnostic decoding:** Uploaded bytes (WAV, MP3, WebM/Opus, OGG, M4A, FLAC, etc.) are piped into `ffmpeg` via `stdin`/`stdout` (`-ac 1 -ar 16000 -f f32le`) with a 15 MB payload guard, 30s decode cap, and 5s timeout.
- **Zero disk persistence (Privacy / PII):** Instead of Starlette's `UploadFile` (which defaults to `SpooledTemporaryFile(max_size=1MB)` and spills uploads > 1 MB to disk), `POST /analyze` streams `multipart/form-data` directly into an in-memory `bytearray` capped at `15 MB` via `python_multipart.MultipartParser`, pipes it through `ffmpeg` in RAM, and frees it when the request completes. Application logs never record filenames or file paths.
- **Single-pass Silero VAD + Quality gating (`good | degraded | insufficient`):**
  - Uses **Silero VAD v5 ONNX** (`onnx-community/silero-vad`, ~2.2 MB) over 32 ms chunks **once per request**, reused across SNR estimation, quality gating, and active-speech extraction.
  - **`insufficient`** if duration `< 0.5s`, active speech `< 0.5s`, overall level `< -50 dBFS`, SNR `< 2.0 dB`, clipping `> 10%`, payload `> 15 MB`, or decode fails — short-circuits inference and returns `"unknown"` (`confidence: 0.0`) without HTTP 500.
  - **`degraded`** if active speech `< 1.5s`, overall level `< -38 dBFS`, SNR `< 14 dB`, or clipping `> 1%`.
- **Active-speech trimming:** Bridges pauses `<= 320 ms` around Silero speech regions and caps inference at 5.0 seconds of active speech.

### 2. Gender Inference (`app/inference.py`)
Three backends sit behind a unified `Predictor` interface (`PREDICTOR_BACKEND=hybrid|neural|acoustic`, defaulting to **`hybrid`**):

| Backend | Method | Strengths / Tradeoffs |
| :--- | :--- | :--- |
| **`acoustic`** | High-pass (65 Hz) + vectorized normalized autocorrelation `F0` + spectral centroid/tilt | Zero external weights; weak in the 155–185 Hz vocal pitch overlap zone. |
| **`neural`** | Quantized ECAPA-TDNN (`C=1024`) ONNX (`Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2`, ~16 MB, VoxCeleb2) | Multi-condition VoxCeleb2 speaker embeddings with internal log-mel filterbanks; noise-resilient and lightweight. |
| **`hybrid` (Default)** | Combines ECAPA-TDNN ONNX (`0.85` good / `0.78` degraded weight) with acoustic `F0`/spectral probability + disagreement & quality dampening (`MIN_CONFIDENCE = 0.58`) | Retains ECAPA-TDNN noise accuracy while calibrating confidence under degraded SNR or cross-signal disagreement; falls back to `acoustic` if weights fail to load. |

### 3. Spoken Language Detection (`app/language.py`)
- **Held-out model selection (38 separate clean + noisy clips across 7 languages):**
  - `christopherthompson81/voxlingua107-lid-onnx` (86.7 MB): 86.1% selective accuracy (`5` errors including high-confidence false positives on Latin/Belarusian), ~22 ms.
  - **`onnx-community/whisper-tiny`** (`onnx/encoder_model.onnx` + `onnx/decoder_model_quantized.onnx`, ~63 MB total): **94.1%–96.9% selective accuracy** (`1–2` errors, clean `"unknown"` abstentions under noise), ~50 ms single-step encoder + decoder pass.
- **Pure ONNX + NumPy:** Slaney 80-bin log-Mel spectrogram computed in pure NumPy over all **99 Whisper languages** (no PyTorch, `transformers`, or `librosa`).
- **Confidence gating & fault isolation:** Loaded and warmed up once at startup; returns `"unknown"` (`name: "unknown"`) if quality is `insufficient` or quality-scaled confidence `< 0.42` (`0.85` scale on `degraded` audio). Runs concurrently with gender inference in `Predictor.predict` and catches load/inference errors so gender predictions still succeed if language inference fails.

### 4. Concurrent Execution & Timing (`app/main.py`)
- Synchronous decode, VAD, quality gating, and ONNX inference run inside `starlette.concurrency.run_in_threadpool` so concurrent uploads do not block the asyncio event loop.
- `processing_ms` starts strictly after multipart upload reading finishes.

---

## Real Evaluation Results (`HF_HUB_OFFLINE=1`, `eval.py --all`)

Measured end-to-end through `POST /analyze` (`hybrid` backend, CPU):

| Suite | Clips | Correct / Wrong / Unknown | Coverage | Selective Acc | Overall Acc | ECE | Mean / P95 Latency |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Gender — Standard** (50 clean + 50 noisy) | 100 | 90 / 1 / 9 | 91.0% | **98.9%** | 90.0% | 0.1119 | 114 / 134 ms |
| **Gender — Clean / Noisy split** | 50 / 50 | Clean `48/0/2` · Noisy `42/1/7` | 96% / 86% | **100.0% / 97.7%** | 96% / 84% | — | 124 / 105 ms mean |
| **Gender — Multilingual** (`ar, fr, hi, ja, ko, ru`) | 120 | 111 / 2 / 7 | 94.2% | **98.2%** | 92.5% | 0.0580 | 113 / 134 ms |
| **Language — Clean + EN Noisy** (120 multi + 20 EN) | 140 | 114 / 7 / 19 | 86.4% | **94.2%** | 81.4% | 0.0784 | 114 / 134 ms |
| **Language — Noisy Multilingual** (pink/white ~5–12 dB SNR) | 120 | 61 / 11 / 48 | 60.0% | **84.7%** | 50.8% | 0.1351 | 115 / 136 ms |

- **Automated tests (`pytest -v`):** **15/15 passing** offline (`< 4s`), verifying contract schema, `> 1 MB` RAM-only uploads without `SpooledTemporaryFile`, `> 15 MB` rejection, single-pass Silero VAD, post-upload `processing_ms` isolation, 5 concurrent `/analyze` requests under 500 ms each, multilingual detection, and language failure isolation.

---

## API & UI

- **`GET /`** — Minimal web UI (`app/static/index.html`) supporting **microphone recording** (`MediaRecorder` -> `WebM/Opus` or `MP4/AAC` with browser WebRTC DSP disabled so mic audio matches raw recordings) and **file upload**, displaying predicted gender, full language name + code, confidence bars, `audio_quality` badge, and latency.
- **`GET /healthz`** — Health probe (`{"ok": true}`).
- **`POST /analyze`** — Multipart upload under field `audio`:

```json
{
  "contact_id": "uuid",
  "gender":      { "prediction": "male|female|unknown", "confidence": 0.901 },
  "age_bracket": { "prediction": "unknown", "confidence": 0.0 },
  "language":    { "prediction": "hi", "name": "Hindi", "confidence": 0.596 },
  "processing_ms": 114,
  "audio_quality": "good"
}
```

---

## Licenses

- **Silero VAD (`onnx-community/silero-vad`):** **MIT License**
- **ECAPA-TDNN Gender Classifier (`Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2`):** **MIT License** *(upstream SpeechBrain VoxCeleb2 weights: Apache-2.0)*
- **Whisper-tiny (`onnx-community/whisper-tiny` / `openai/whisper-tiny`):** **Apache-2.0 License** *(upstream `openai/whisper` code: MIT License)*
- **System / Python runtime:** `ffmpeg` (LGPL/GPL depending on distro build), FastAPI / Pydantic / Uvicorn / NumPy / SciPy / ONNX Runtime / httpx / loguru (MIT / BSD-3-Clause / Apache-2.0).

---

## Known Limitations

- **`age_bracket` is not implemented:** Intentionally returns `{"prediction": "unknown", "confidence": 0.0}` to keep the response contract stable.
- **Hindi / Urdu acoustic overlap (`whisper-tiny`):** Spoken Hindi and Urdu are acoustically close, so `whisper-tiny` splits probability mass between `hi` and `ur` on short or noisy utterances (causing occasional `ur` predictions or `unknown` abstentions below `0.42`).
- **Low-SNR / short audio abstentions:** Clips under `0.5s` active speech, `< -50 dBFS`, `< 2.0 dB` SNR, or `> 10%` clipping are gated as `insufficient` (`unknown`), and noisy multilingual language coverage drops to `60.0%` as uncertain predictions abstain safely.
- **Pitch overlap & non-standard acoustics:** Speakers in the `155–185 Hz` `F0` overlap region, heavy falsetto, or severe narrowband distortion can reduce gender confidence or trigger `unknown`.
- **Payload & duration bounds:** Uploads are capped at **15 MB** in memory and decoded up to **30 seconds** (`ffmpeg` 5s timeout); inference analyzes the first **5.0 seconds** of active speech.
- **Browser compatibility:** Live microphone capture requires HTTPS or `localhost` and disables browser `echoCancellation` / `noiseSuppression` / `autoGainControl` via `getUserMedia` constraints (if ignored by a specific browser/OS mic mode, audio preprocessing may still apply).

---

## Running Locally

Requires Python 3.12+ and `ffmpeg`.

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload       # open http://localhost:8000
```

Run tests & evaluations offline:

```bash
HF_HUB_OFFLINE=1 pytest -v
HF_HUB_OFFLINE=1 python eval.py --all
```

Switch gender backend if desired:

```bash
PREDICTOR_BACKEND=acoustic uvicorn app.main:app
```

## Running with Docker Compose

`Dockerfile` installs `ffmpeg`, pinned Python dependencies, pre-downloads all ONNX weights (`Silero VAD`, `ECAPA-TDNN`, `Whisper-tiny`, ~82 MB total) at build time, excludes `samples/` via `.dockerignore`, and sets `HF_HUB_OFFLINE=1` for fully offline runtime execution:

```bash
docker compose up --build
```
