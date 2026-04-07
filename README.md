# live-transcribe

Real-time speech-to-text in your terminal. Uses OpenAI's Whisper model locally — no API keys, no cloud, everything runs on your machine.

## Features

- Local transcription via [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- Voice Activity Detection (VAD) via [Silero VAD](https://github.com/snakers4/silero-vad) — transcribes on natural speech boundaries, not fixed time chunks
- Live hotkeys to swap models and tune parameters without restarting
- Cancellable model downloads

## Requirements

- macOS (uses `termios` for hotkeys)
- Python 3.10+
- [Homebrew](https://brew.sh) (for portaudio)

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/live-transcribe-test-cli.git
cd live-transcribe-test-cli
./setup.sh
```

## Usage

```bash
./transcribe
```

With options:

```bash
./transcribe --model small --silence 600 --vad-threshold 0.3 --language en
```

Without VAD (fixed-size chunks):

```bash
./transcribe --no-vad --chunk 2
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `base` | Whisper model: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--silence` | `400` | Silence duration (ms) before transcription triggers (VAD mode) |
| `--vad-threshold` | `0.5` | VAD sensitivity (0.0-1.0, lower = more sensitive) |
| `--language` | `en` | Language code |
| `--no-vad` | | Disable VAD, use fixed-size chunks instead |
| `--chunk` | `3.0` | Chunk size in seconds (non-VAD mode) |

## Hotkeys

While running, press:

| Key | Action |
|-----|--------|
| `1`-`5` | Switch Whisper model (1=tiny, 2=base, 3=small, 4=medium, 5=large-v3) |
| `v` | Toggle VAD on/off |
| `[` / `]` | Decrease / increase silence trigger by 50ms (VAD) or chunk size by 0.5s (non-VAD) |
| `-` / `+` | Decrease / increase VAD threshold by 0.05 |
| `s` | Show current settings |
| `q` | Quit |

## Models

Models are downloaded from Hugging Face on first use and cached locally (~/.cache/huggingface/).

| Model | Size | Notes |
|-------|------|-------|
| tiny | ~75 MB | Fastest, least accurate |
| base | ~140 MB | Good balance for testing |
| small | ~460 MB | Noticeably more accurate |
| medium | ~1.4 GB | High accuracy, slower |
| large-v3 | ~2.9 GB | Best accuracy, slowest |
