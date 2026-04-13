"""
Intent Classification Module
==============================
Classifies user intent from transcribed text using an LLM.
Supports compound commands and returns confidence + reasoning.

Supported Intents:
  - create_file        : Create a blank file or folder
  - write_code         : Generate and save code to a file
  - summarize_text     : Summarize provided text or a document
  - general_chat       : Conversational, question, or unstructured input
  - open_file          : Read/display contents of a file (bonus)
  - compound           : Multiple intents detected (handled by executor)
"""

import os
import json
import re


INTENT_SYSTEM_PROMPT = """You are an intent classification engine for a voice-controlled local AI agent named ARIA.

Your job is to analyze the user's transcribed speech and return a structured JSON classification.

SUPPORTED INTENTS:
- create_file     : User wants to create a file or folder (without writing code into it)
- write_code      : User wants code generated and saved into a file
- summarize_text  : User wants to summarize some text/document
- general_chat    : Casual conversation, questions, or unsupported requests
- compound        : User has MULTIPLE distinct intents in one command

COMPOUND COMMANDS:
If the user asks for two or more actions (e.g., "Summarize this and save it to summary.txt"), set intent to "compound"
and list each individual intent in sub_intents.

Return ONLY valid JSON, no preamble, no markdown fences. Format:
{
  "intent": "<one of the supported intents>",
  "confidence": <0.0 to 1.0>,
  "reasoning": "<one sentence explaining why>",
  "sub_intents": ["<intent1>", "<intent2>"],  // only for compound
  "filename_hint": "<suggested filename if mentioned or inferable, else null>",
  "language_hint": "<programming language if write_code, else null>"
}
"""


def classify_intent(
    transcription: str,
    context_summary: str = "",
    backend: str = "Groq LLaMA"
) -> dict:
    """
    Classify the intent of a transcribed command.

    Args:
        transcription: The transcribed text
        context_summary: Optional session memory summary for context
        backend: Which LLM backend to use

    Returns:
        dict with intent, confidence, reasoning, sub_intents, filename_hint, language_hint
    """
    user_message = f"Transcription: \"{transcription}\""
    if context_summary:
        user_message += f"\n\nSession context: {context_summary}"

    if "Groq" in backend:
        return _classify_groq(user_message)
    elif "Ollama" in backend:
        return _classify_ollama(user_message)
    elif "OpenAI" in backend:
        return _classify_openai(user_message)
    else:
        return _classify_groq(user_message)


def _classify_groq(user_message: str) -> dict:
    """Use Groq API with LLaMA 3.3 70B for intent classification."""
    try:
        from groq import Groq
    except ImportError:
        raise ImportError("groq package not installed. Run: pip install groq")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set in environment variables.")

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=0.1,
        max_tokens=512,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content.strip()
    return _parse_json_safe(raw)


def _classify_ollama(user_message: str) -> dict:
    """Use local Ollama (llama3 / mistral)."""
    try:
        import requests
    except ImportError:
        raise ImportError("requests not installed")

    payload = {
        "model": os.getenv("OLLAMA_MODEL", "llama3"),
        "messages": [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1}
    }

    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    resp = requests.post(f"{ollama_url}/api/chat", json=payload, timeout=60)
    resp.raise_for_status()

    raw = resp.json()["message"]["content"]
    return _parse_json_safe(raw)


def _classify_openai(user_message: str) -> dict:
    """Use OpenAI GPT-4o-mini for classification."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai not installed")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set")

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=0.1,
        max_tokens=512,
        response_format={"type": "json_object"}
    )
    raw = response.choices[0].message.content.strip()
    return _parse_json_safe(raw)


def _parse_json_safe(raw: str) -> dict:
    """Safely parse JSON from LLM output with fallback."""
    try:
        # Strip markdown fences if present
        cleaned = re.sub(r"```json|```", "", raw).strip()
        result = json.loads(cleaned)
        # Ensure required fields
        result.setdefault("intent", "general_chat")
        result.setdefault("confidence", 0.7)
        result.setdefault("reasoning", "Classified from transcription.")
        result.setdefault("sub_intents", [])
        result.setdefault("filename_hint", None)
        result.setdefault("language_hint", None)
        return result
    except (json.JSONDecodeError, Exception) as e:
        # Graceful degradation
        return {
            "intent": "general_chat",
            "confidence": 0.4,
            "reasoning": f"Could not parse LLM response: {e}",
            "sub_intents": [],
            "filename_hint": None,
            "language_hint": None,
        }
