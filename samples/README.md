# Sample Audio & Evaluation Set

Organized into labeled folders for testing and evaluation (`eval.py`):

- `samples/male/` — 25 clean male speech clips (`WAV` / `MP3`)
- `samples/female/` — 25 clean female speech clips (`MP3`)
- `samples/noisy/male/` — 25 noisy male speech clips (`WAV` / `MP3` / `WebM`)
- `samples/noisy/female/` — 25 noisy female speech clips (`WAV` / `MP3` / `WebM`)

Quick ways to record or convert a clip:

```bash
# from any audio/video file you have (needs ffmpeg):
ffmpeg -i input.mp3 -ac 1 -ar 16000 samples/male/sample.wav

# or record 5 seconds from your mic (macOS, needs ffmpeg + avfoundation):
ffmpeg -f avfoundation -i ":0" -t 5 -ac 1 -ar 16000 samples/male/sample.wav
```

Run the evaluation harness (using the `hybrid` backend):

```bash
python eval.py
```

The test suite in `tests/test_analyze.py` expects `samples/male/sample.wav`.
