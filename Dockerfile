FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV HF_HOME=/app/.cache/huggingface

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-fetch public ONNX weights (~82 MB total) at build time so startup is instant
RUN python -c "from huggingface_hub import hf_hub_download; \
    hf_hub_download('onnx-community/silero-vad', 'onnx/model.onnx'); \
    hf_hub_download('Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2', 'config.json'); \
    hf_hub_download('Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2', 'preprocessor_config.json'); \
    hf_hub_download('Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2', 'onnx/model_quantized.onnx'); \
    hf_hub_download('onnx-community/whisper-tiny', 'tokenizer_config.json'); \
    hf_hub_download('onnx-community/whisper-tiny', 'onnx/encoder_model.onnx'); \
    hf_hub_download('onnx-community/whisper-tiny', 'onnx/decoder_model_quantized.onnx')"

ENV HF_HUB_OFFLINE=1

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
