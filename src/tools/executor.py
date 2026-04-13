"""
Tool Executor Module
======================
Dispatches intent to the appropriate tool and returns structured results.
Supports compound commands, graceful error handling, and safe file I/O.

All file operations are sandboxed to the output/ directory.
"""

import os
import re
import json
from datetime import datetime
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# ─── Dispatcher ───────────────────────────────────────────────────────────────

def execute_tool(
    intent: str,
    transcription: str,
    context_text: str = "",
    extra: dict = None
) -> dict:
    """
    Execute the tool corresponding to the detected intent.

    For compound intents, chains multiple tool calls together.

    Returns a dict with:
      - status: "success" | "error"
      - action_taken: human-readable description
      - output: string content to display
      - output_type: "text" | "code" | "markdown"
      - files_created: list of relative filenames
      - error: error message if status == "error"
    """
    extra = extra or {}
    context_text = extra.get("context_text", context_text) or ""

    try:
        if intent == "compound":
            return _handle_compound(transcription, context_text, extra)
        elif intent == "create_file":
            return _tool_create_file(transcription, context_text)
        elif intent == "write_code":
            return _tool_write_code(transcription, context_text)
        elif intent == "summarize_text":
            return _tool_summarize(transcription, context_text)
        elif intent == "general_chat":
            return _tool_chat(transcription, context_text)
        else:
            return _tool_chat(transcription, context_text)
    except Exception as e:
        return {
            "status": "error",
            "action_taken": f"Attempted: {intent}",
            "output": "",
            "output_type": "text",
            "files_created": [],
            "error": str(e),
        }


# ─── Compound Handler ─────────────────────────────────────────────────────────

def _handle_compound(transcription: str, context_text: str, extra: dict) -> dict:
    """Execute multiple intents chained together."""
    # Re-classify sub-intents from the stored result
    sub_intents = extra.get("sub_intents", ["general_chat"])
    if not sub_intents:
        sub_intents = ["general_chat"]

    combined_output = []
    all_files = []
    actions = []
    last_output = ""

    for sub_intent in sub_intents:
        sub_extra = {**extra, "prev_output": last_output}
        result = execute_tool(sub_intent, transcription, context_text, sub_extra)
        combined_output.append(f"**{sub_intent.replace('_', ' ').title()}:**\n{result.get('output', '')}")
        all_files.extend(result.get("files_created", []))
        actions.append(result.get("action_taken", ""))
        last_output = result.get("output", "")

    return {
        "status": "success",
        "action_taken": " → ".join(actions),
        "output": "\n\n---\n\n".join(combined_output),
        "output_type": "markdown",
        "files_created": all_files,
        "error": None,
    }


# ─── Tools ────────────────────────────────────────────────────────────────────

def _tool_create_file(transcription: str, context_text: str) -> dict:
    """Create a file or folder based on the transcription."""
    # Extract filename from transcription
    filename = _extract_filename(transcription) or f"file_{_timestamp()}.txt"
    filepath = OUTPUT_DIR / filename

    # Prevent directory traversal
    filepath = OUTPUT_DIR / Path(filename).name

    # Create parent dirs if needed
    filepath.parent.mkdir(parents=True, exist_ok=True)

    content = context_text if context_text else f"# Created by ARIA\n# Command: {transcription}\n# Timestamp: {datetime.now().isoformat()}\n"
    filepath.write_text(content, encoding="utf-8")

    return {
        "status": "success",
        "action_taken": f"Created file `output/{filename}`",
        "output": f"File `{filename}` created successfully in the output/ folder.",
        "output_type": "text",
        "files_created": [f"output/{filename}"],
        "language": None,
    }


def _tool_write_code(transcription: str, context_text: str) -> dict:
    """Generate code using LLM and save to a file."""
    # Determine language and filename
    language = _detect_language(transcription) or "python"
    ext_map = {
        "python": ".py", "javascript": ".js", "typescript": ".ts",
        "java": ".java", "go": ".go", "rust": ".rs", "bash": ".sh",
        "html": ".html", "css": ".css", "sql": ".sql", "c": ".c",
        "cpp": ".cpp", "ruby": ".rb", "php": ".php"
    }
    ext = ext_map.get(language, ".py")
    filename = _extract_filename(transcription) or f"generated_{_timestamp()}{ext}"
    if not filename.endswith(ext) and "." not in filename:
        filename = filename + ext

    # Generate code via LLM
    code = _generate_code(transcription, language)
    filepath = OUTPUT_DIR / Path(filename).name
    filepath.write_text(code, encoding="utf-8")

    return {
        "status": "success",
        "action_taken": f"Generated {language} code → saved as `output/{filename}`",
        "output": code,
        "output_type": "code",
        "language": language,
        "files_created": [f"output/{filename}"],
    }


def _tool_summarize(transcription: str, context_text: str) -> dict:
    """Summarize provided text. Optionally save to file."""
    if not context_text.strip():
        return {
            "status": "error",
            "action_taken": "Attempted summarization",
            "output": "No text provided to summarize. Please paste content in the 'Add Text Context' section.",
            "output_type": "text",
            "files_created": [],
            "error": "No context text provided."
        }

    summary = _generate_summary(transcription, context_text)

    # Check if user wants it saved
    save_requested = any(w in transcription.lower() for w in ["save", "write", "file", "store", "output"])
    files_created = []

    if save_requested:
        filename = _extract_filename(transcription) or f"summary_{_timestamp()}.txt"
        filepath = OUTPUT_DIR / Path(filename).name
        filepath.write_text(summary, encoding="utf-8")
        files_created = [f"output/{filename}"]
        action = f"Summarized text → saved as `output/{filename}`"
    else:
        action = "Summarized provided text"

    return {
        "status": "success",
        "action_taken": action,
        "output": summary,
        "output_type": "markdown",
        "files_created": files_created,
    }


def _tool_chat(transcription: str, context_text: str) -> dict:
    """Handle general chat / Q&A."""
    response = _generate_chat_response(transcription, context_text)
    return {
        "status": "success",
        "action_taken": "Responded to general chat query",
        "output": response,
        "output_type": "markdown",
        "files_created": [],
    }


# ─── LLM Helpers ──────────────────────────────────────────────────────────────

def _call_llm(system_prompt: str, user_message: str) -> str:
    """Call the configured LLM. Defaults to Groq."""
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        return _call_groq(system_prompt, user_message, api_key)
    # Try Ollama fallback
    try:
        return _call_ollama(system_prompt, user_message)
    except Exception:
        return "I was unable to connect to any LLM backend. Please check your API keys."


def _call_groq(system_prompt: str, user_message: str, api_key: str) -> str:
    from groq import Groq
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        temperature=0.3,
        max_tokens=2048,
    )
    return response.choices[0].message.content.strip()


def _call_ollama(system_prompt: str, user_message: str) -> str:
    import requests
    payload = {
        "model": os.getenv("OLLAMA_MODEL", "llama3"),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "stream": False,
    }
    url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    resp = requests.post(f"{url}/api/chat", json=payload, timeout=60)
    return resp.json()["message"]["content"].strip()


def _generate_code(transcription: str, language: str) -> str:
    system = f"""You are an expert {language} programmer. 
Generate clean, well-commented, production-ready {language} code based on the user's request.
Include docstrings and type hints where appropriate.
Return ONLY the code, no explanation or markdown fences."""

    return _call_llm(system, f"Request: {transcription}")


def _generate_summary(transcription: str, context_text: str) -> str:
    system = """You are a precise text summarizer. 
Create a clear, structured summary with:
- A one-sentence TL;DR at the top
- Key points as bullet points
- Any action items or conclusions

Use Markdown formatting."""

    return _call_llm(system, f"Request: {transcription}\n\nText to summarize:\n{context_text}")


def _generate_chat_response(transcription: str, context_text: str) -> str:
    system = """You are ARIA, a helpful and knowledgeable local AI agent.
Answer the user's question clearly and concisely. Use Markdown if it helps structure the response."""

    msg = transcription
    if context_text:
        msg += f"\n\nContext:\n{context_text}"

    return _call_llm(system, msg)


# ─── Utility Helpers ──────────────────────────────────────────────────────────

def _extract_filename(text: str) -> str | None:
    """Try to extract a filename from the transcription."""
    # Look for quoted filenames
    quoted = re.findall(r'["\']([^"\']+\.[a-zA-Z]{1,5})["\']', text)
    if quoted:
        return quoted[0]

    # Look for explicit patterns: "called X", "named X", "to X.ext"
    patterns = [
        r'\bcalled\s+([\w_\-]+(?:\.[a-z]{1,5})?)',
        r'\bnamed\s+([\w_\-]+(?:\.[a-z]{1,5})?)',
        r'\bto\s+([\w_\-]+\.[a-z]{1,5})',
        r'\bfile\s+([\w_\-]+\.[a-z]{1,5})',
        r'\bas\s+([\w_\-]+\.[a-z]{1,5})',
        r'\bsave\s+(?:it\s+)?(?:as\s+|to\s+)?([\w_\-]+\.[a-z]{1,5})',
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def _detect_language(text: str) -> str:
    """Detect programming language from transcription."""
    lang_keywords = {
        "python": ["python", "py", ".py"],
        "javascript": ["javascript", "js", "node", "react", "vue"],
        "typescript": ["typescript", "ts"],
        "java": ["java", "spring"],
        "go": ["golang", "go "],
        "rust": ["rust", "cargo"],
        "bash": ["bash", "shell", "script", "sh"],
        "html": ["html", "webpage", "web page", "website"],
        "css": ["css", "stylesheet"],
        "sql": ["sql", "query", "database", "sqlite"],
        "c": [" c ", "c program"],
        "cpp": ["c++", "cpp"],
    }
    text_lower = text.lower()
    for lang, keywords in lang_keywords.items():
        if any(kw in text_lower for kw in keywords):
            return lang
    return "python"  # Default


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
