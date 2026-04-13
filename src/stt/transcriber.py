"""
Speech-to-Text Transcription Module
=====================================
Supports: Groq Whisper API (default), OpenAI Whisper API, Local Whisper
"""

import os
import io
import tempfile
from pathlib import Path


def transcribe_audio(audio_bytes: bytes, filename: str, backend: str = "Groq (API)") -> tuple[str, str]:
    """
    Transcribe audio bytes to text.

    Args:
        audio_bytes: Raw audio data
        filename: Original filename (used to infer extension)
        backend: STT backend to use

    Returns:
        (transcription_text, model_name)
    """
    ext = Path(filename).suffix.lower() or ".wav"

    if "Groq" in backend:
        return _transcribe_groq(audio_bytes, ext)
    elif "OpenAI" in backend:
        return _transcribe_openai(audio_bytes, ext)
    elif "Local" in backend:
        return _transcribe_local(audio_bytes, ext)
    else:
        return _transcribe_groq(audio_bytes, ext)


def _transcribe_groq(audio_bytes: bytes, ext: str) -> tuple[str, str]:
    """Use Groq's Whisper large-v3 API."""
    try:
        from groq import Groq
    except ImportError:
        raise ImportError("groq package not installed. Run: pip install groq")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set in environment variables.")

    client = Groq(api_key=api_key)

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as f:
            transcription = client.audio.transcriptions.create(
                file=(Path(tmp_path).name, f.read()),
                model="whisper-large-v3",
                response_format="text",
                language="en",
                temperature=0.0
            )
        return str(transcription).strip(), "whisper-large-v3 (Groq)"
    finally:
        os.unlink(tmp_path)


def _transcribe_openai(audio_bytes: bytes, ext: str) -> tuple[str, str]:
    """Use OpenAI Whisper-1 API."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package not installed. Run: pip install openai")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set in environment variables.")

    client = OpenAI(api_key=api_key)

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as f:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                response_format="text"
            )
        return str(transcript).strip(), "whisper-1 (OpenAI)"
    finally:
        os.unlink(tmp_path)


def _transcribe_local(audio_bytes: bytes, ext: str) -> tuple[str, str]:
    """
    Use local HuggingFace Whisper model.
    Falls back to Groq if CUDA/memory not available.
    """
    try:
        import torch
        from transformers import pipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            # Warn user — local Whisper on CPU is slow
            print("⚠️  Running Whisper on CPU. This may take 30–60s for longer audio.")

        whisper = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-base",  # Use base for speed; swap to medium/large for accuracy
            device=device,
            chunk_length_s=30,
            stride_length_s=5,
        )

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            result = whisper(tmp_path, return_timestamps=False)
            return result["text"].strip(), "whisper-base (local HuggingFace)"
        finally:
            os.unlink(tmp_path)

    except Exception as e:
        print(f"Local Whisper failed: {e}. Falling back to Groq API.")
        return _transcribe_groq(audio_bytes, ext)
