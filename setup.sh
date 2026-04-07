#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Check for Python 3
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 is required but not found."
    exit 1
fi

# Check for portaudio (required by sounddevice)
if ! brew list portaudio &> /dev/null 2>&1; then
    echo "Installing portaudio (required for microphone access)..."
    brew install portaudio
fi

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Install dependencies
echo "Installing dependencies..."
source venv/bin/activate
pip install -q -r requirements.txt

echo ""
echo "Setup complete! Run the transcriber with:"
echo ""
echo "  $SCRIPT_DIR/transcribe"
echo ""
