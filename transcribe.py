#!/usr/bin/env python3
"""Live microphone transcription using faster-whisper + Silero VAD."""

import argparse
import logging
import os
import sys
import queue
import threading
import time
import tty
import termios
import warnings
import numpy as np

# Suppress HF Hub warnings and noisy library output
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
warnings.filterwarnings("ignore", message=".*unauthenticated.*HF Hub.*")
warnings.filterwarnings("ignore", message=".*leaked semaphore.*")
warnings.filterwarnings("ignore", category=UserWarning, module="multiprocessing")
warnings.filterwarnings("ignore", category=UserWarning, module="resource_tracker")

warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils").setLevel(logging.ERROR)

import sounddevice as sd
import torch
from silero_vad import load_silero_vad
from faster_whisper import WhisperModel

VALID_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
MODEL_SIZES = {
    "tiny": "~75 MB",
    "base": "~140 MB",
    "small": "~460 MB",
    "medium": "~1.4 GB",
    "large-v3": "~2.9 GB",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Live microphone transcription")
    parser.add_argument(
        "--model", default="base", choices=VALID_MODELS,
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--silence", type=int, default=400,
        help="Silence duration in ms to trigger transcription (default: 400)",
    )
    parser.add_argument(
        "--vad-threshold", type=float, default=0.5,
        help="VAD speech probability threshold 0.0-1.0 (default: 0.5)",
    )
    parser.add_argument(
        "--language", default="en",
        help="Language code for transcription (default: en)",
    )
    parser.add_argument(
        "--no-vad", action="store_true",
        help="Disable VAD, use fixed-size chunks instead",
    )
    parser.add_argument(
        "--chunk", type=float, default=3.0,
        help="Chunk size in seconds when VAD is off (default: 3.0)",
    )
    return parser.parse_args()


class Settings:
    """Mutable settings that can be changed via hotkeys."""

    def __init__(self, args):
        self.model_size = args.model
        self.silence_ms = args.silence
        self.vad_threshold = args.vad_threshold
        self.language = args.language
        self.vad_enabled = not args.no_vad
        self.chunk_seconds = args.chunk  # Chunk size for non-VAD mode
        self.sample_rate = 16000
        self.vad_chunk_samples = 512  # Silero VAD requires 512 at 16kHz
        self.chunk_ms = self.vad_chunk_samples * 1000 // self.sample_rate

    @property
    def silence_chunks_needed(self):
        return max(1, int(self.silence_ms / self.chunk_ms))


def rprint(text=""):
    """Print that works correctly in both normal and raw terminal mode."""
    lines = text.split("\n")
    sys.stdout.write("\r\n".join(lines) + "\r\n")
    sys.stdout.flush()


def print_settings(settings):
    if settings.vad_enabled:
        rprint(f"""  Model:              Whisper {settings.model_size}
  VAD:                Silero (enabled)
  VAD threshold:      {settings.vad_threshold}
  VAD chunk:          {settings.chunk_ms}ms
  Silence trigger:    {settings.silence_ms}ms
  Language:           {settings.language}
  Sample rate:        {settings.sample_rate} Hz""")
    else:
        rprint(f"""  Model:              Whisper {settings.model_size}
  VAD:                off
  Chunk size:         {settings.chunk_seconds}s
  Language:           {settings.language}
  Sample rate:        {settings.sample_rate} Hz""")


def print_hotkey_legend(settings):
    model_list = "  ".join(f"{i+1}={m}" for i, m in enumerate(VALID_MODELS))
    lines = [
        "Hotkeys:",
        f"  1-{len(VALID_MODELS)}         Select Whisper model ({model_list})",
        "  v           Toggle VAD on/off",
    ]
    if settings.vad_enabled:
        lines.append("  [ / ]       Decrease / increase silence trigger by 50ms")
        lines.append("  - / +       Decrease / increase VAD threshold by 0.05")
    else:
        lines.append("  [ / ]       Decrease / increase chunk size by 0.5s")
    lines.append("  s           Show current settings")
    lines.append("  q / Ctrl+C  Quit")
    rprint("\n".join(lines))


def start_key_listener(key_queue):
    """Read single keypresses in a background thread."""
    def listener():
        try:
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
        except (termios.error, ValueError):
            return  # Not a real terminal — skip hotkeys
        try:
            tty.setraw(fd)
            while True:
                ch = sys.stdin.read(1)
                if ch:
                    if ch == "\x03":  # Ctrl+C in raw mode
                        ch = "q"
                    key_queue.put(ch)
                if ch == "q":
                    break
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    t = threading.Thread(target=listener, daemon=True)
    t.start()
    return t


def _switch_model(settings, whisper_holder, new_model, key_queue):
    """Switch to a new model, with download cancellation support. Returns True if successful."""
    old_model = settings.model_size
    settings.model_size = new_model
    cached = is_model_cached(new_model)
    size = MODEL_SIZES.get(new_model, "")
    if cached:
        label = f"\r\033[K  → Loading Whisper {new_model}"
    else:
        label = f"\r\033[K  → Downloading Whisper {new_model} ({size}) from Hugging Face (press any key to cancel)"

    def cancel_check():
        return not key_queue.empty()

    new_whisper = load_with_dots(
        label,
        lambda: WhisperModel(new_model, device="cpu", compute_type="int8"),
        cancel_check=None if cached else cancel_check,
    )
    if new_whisper is None:
        # Cancelled — revert
        settings.model_size = old_model
        # Drain any keys that were pressed to cancel
        while not key_queue.empty():
            key_queue.get_nowait()
        print(f"\r\033[K  → Reverted to Whisper {old_model}", flush=True)
        return False
    whisper_holder["model"] = new_whisper
    return True


def handle_hotkey(ch, settings, whisper_holder, key_queue):
    """Process a hotkey press. Returns True if should quit."""
    if ch in "12345":
        idx = int(ch) - 1
        if idx < len(VALID_MODELS):
            new_model = VALID_MODELS[idx]
            if new_model == settings.model_size:
                print(f"\r\033[K  → Already using Whisper {new_model}", flush=True)
            else:
                _switch_model(settings, whisper_holder, new_model, key_queue)

    elif ch == "v":
        settings.vad_enabled = not settings.vad_enabled
        state = "on" if settings.vad_enabled else "off"
        print(f"\r\033[K  → VAD: {state}", flush=True)

    elif ch == "[":
        if settings.vad_enabled:
            settings.silence_ms = max(100, settings.silence_ms - 50)
            print(f"\r\033[K  → Silence trigger: {settings.silence_ms}ms", flush=True)
        else:
            settings.chunk_seconds = round(max(0.5, settings.chunk_seconds - 0.5), 1)
            print(f"\r\033[K  → Chunk size: {settings.chunk_seconds}s", flush=True)

    elif ch == "]":
        if settings.vad_enabled:
            settings.silence_ms = min(2000, settings.silence_ms + 50)
            print(f"\r\033[K  → Silence trigger: {settings.silence_ms}ms", flush=True)
        else:
            settings.chunk_seconds = round(min(10.0, settings.chunk_seconds + 0.5), 1)
            print(f"\r\033[K  → Chunk size: {settings.chunk_seconds}s", flush=True)

    elif ch in ("-", "_"):
        settings.vad_threshold = round(max(0.05, settings.vad_threshold - 0.05), 2)
        print(f"\r\033[K  → VAD threshold: {settings.vad_threshold}", flush=True)

    elif ch in ("+", "="):
        settings.vad_threshold = round(min(0.95, settings.vad_threshold + 0.05), 2)
        print(f"\r\033[K  → VAD threshold: {settings.vad_threshold}", flush=True)

    elif ch == "s":
        print_settings(settings)

    elif ch == "q":
        return True

    return False


def load_with_dots(label, load_fn, cancel_check=None):
    """Run load_fn in a thread, showing animated dots until it finishes.

    cancel_check: optional callable that returns True if the user wants to cancel.
    Returns None if cancelled, otherwise the result of load_fn.
    """
    result = [None]
    error = [None]

    def worker():
        try:
            result[0] = load_fn()
        except Exception as e:
            error[0] = e

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    sys.stdout.write(f"{label}")
    sys.stdout.flush()
    while t.is_alive():
        t.join(timeout=0.5)
        if cancel_check and cancel_check():
            sys.stdout.write(" cancelled\n")
            sys.stdout.flush()
            return None
        sys.stdout.write(".")
        sys.stdout.flush()
    sys.stdout.write(" done\n")
    sys.stdout.flush()

    if error[0]:
        raise error[0]
    return result[0]


def is_model_cached(model_size):
    """Check if the model is already downloaded in the HF cache."""
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    model_name = f"models--Systran--faster-whisper-{model_size}"
    return os.path.isdir(os.path.join(cache_dir, model_name))


def main():
    args = parse_args()
    settings = Settings(args)

    cached = is_model_cached(settings.model_size)
    if cached:
        label = f"Loading Whisper model ({settings.model_size})"
    else:
        size = MODEL_SIZES.get(settings.model_size, "")
        label = f"Downloading Whisper model ({settings.model_size}, {size}) from Hugging Face"
    whisper_holder = {
        "model": load_with_dots(label, lambda: WhisperModel(settings.model_size, device="cpu", compute_type="int8"))
    }

    vad_model = load_with_dots("Loading Silero VAD", load_silero_vad)

    print("Ready.")
    print_settings(settings)
    print_hotkey_legend(settings)
    print("Listening... (Ctrl+C to stop)")
    sys.stdout.write("\033[?25l")  # Hide cursor
    sys.stdout.flush()

    audio_queue = queue.Queue()
    key_queue = queue.Queue()

    def audio_callback(indata, frames, time, status):
        if status:
            print(f"\r\033[K[audio warning: {status}]", file=sys.stderr, flush=True)
        audio_queue.put(indata.copy())

    start_key_listener(key_queue)

    speech_buffer = []
    silent_chunks = 0
    is_speaking = False
    novad_buffer = []
    indicator_showing = [False]

    def show_recording_indicator(buffered_seconds):
        """Show live recording indicator with elapsed time."""
        sys.stdout.write(f"\r\033[K  \033[31m●\033[0m recording... {buffered_seconds:.1f}s")
        sys.stdout.flush()
        indicator_showing[0] = True

    def clear_indicator():
        """Clear any live indicator from the current line."""
        if indicator_showing[0]:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            indicator_showing[0] = False

    def transcribe_audio(audio_data):
        """Transcribe audio and print results with timestamp."""
        clear_indicator()

        min_samples = settings.sample_rate // 4  # 250ms minimum
        if len(audio_data) < min_samples:
            return

        # Show transcribing state
        sys.stdout.write(f"\r\033[K  \033[33m⟳\033[0m transcribing...")
        sys.stdout.flush()

        segments, _ = whisper_holder["model"].transcribe(
            audio_data, language=settings.language
        )
        for segment in segments:
            text = segment.text.strip()
            if text:
                ts = time.strftime("%H:%M:%S")
                sys.stdout.write(f"\r\033[K\033[90m[{ts}]\033[0m {text}\r\n")
                sys.stdout.flush()

    # Always use small blocksize so we can switch modes on the fly
    with sd.InputStream(
        samplerate=settings.sample_rate,
        channels=1,
        dtype="float32",
        blocksize=settings.vad_chunk_samples,
        callback=audio_callback,
    ):
        try:
            while True:
                # Check for hotkey presses (non-blocking)
                while not key_queue.empty():
                    ch = key_queue.get_nowait()
                    clear_indicator()
                    if handle_hotkey(ch, settings, whisper_holder, key_queue):
                        raise KeyboardInterrupt

                # Get audio chunk (with timeout so we can check keys)
                try:
                    chunk = audio_queue.get(timeout=0.05).flatten()
                except queue.Empty:
                    continue

                if settings.vad_enabled:
                    # VAD mode: buffer speech, transcribe on silence
                    chunk_tensor = torch.from_numpy(chunk)
                    speech_prob = vad_model(chunk_tensor, settings.sample_rate).item()
                    has_speech = speech_prob > settings.vad_threshold

                    if has_speech:
                        speech_buffer.append(chunk)
                        silent_chunks = 0
                        is_speaking = True
                        buffered_s = len(speech_buffer) * settings.vad_chunk_samples / settings.sample_rate
                        show_recording_indicator(buffered_s)
                    elif is_speaking:
                        speech_buffer.append(chunk)
                        silent_chunks += 1

                        if silent_chunks >= settings.silence_chunks_needed:
                            transcribe_audio(np.concatenate(speech_buffer))
                            speech_buffer = []
                            silent_chunks = 0
                            is_speaking = False
                else:
                    # Non-VAD mode: fixed-size chunks
                    novad_buffer.append(chunk)
                    buffered_seconds = len(novad_buffer) * settings.vad_chunk_samples / settings.sample_rate
                    show_recording_indicator(buffered_seconds)
                    if buffered_seconds >= settings.chunk_seconds:
                        audio_data = np.concatenate(novad_buffer)
                        # Skip silent chunks
                        if np.max(np.abs(audio_data)) > 0.01:
                            transcribe_audio(audio_data)
                        else:
                            clear_indicator()
                        novad_buffer.clear()

        except KeyboardInterrupt:
            clear_indicator()
            # Flush any remaining audio
            remaining = speech_buffer if settings.vad_enabled else novad_buffer
            if remaining:
                transcribe_audio(np.concatenate(remaining))
            sys.stdout.write("\033[?25h")  # Restore cursor
            sys.stdout.flush()
            print("\r\033[KStopped.")


if __name__ == "__main__":
    import io
    try:
        main()
    finally:
        sys.stdout.write("\033[?25h")  # Restore cursor in case of unexpected exit
        sys.stdout.flush()
        # Suppress noisy resource_tracker warnings on exit
        sys.stderr = io.StringIO()
