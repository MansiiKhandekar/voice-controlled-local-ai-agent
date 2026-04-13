"""
Session Memory Module
======================
Maintains persistent in-session history of all commands, intents, and results.
Provides context summaries to improve multi-turn intent classification.
"""

import json
from datetime import datetime
from pathlib import Path

MEMORY_FILE = Path(__file__).parent.parent.parent / "memory" / "session.json"
MEMORY_FILE.parent.mkdir(exist_ok=True)


class SessionMemory:
    """
    Manages in-session memory for ARIA.
    Persists to disk so memory survives Streamlit reruns.
    """

    def __init__(self):
        self._history: list[dict] = []
        self._load()

    def add(self, transcription: str, intent: str, result: dict) -> None:
        """Record a completed command to memory."""
        entry = {
            "id": len(self._history) + 1,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "transcription": transcription,
            "intent": intent,
            "action_taken": result.get("action_taken", ""),
            "files_created": result.get("files_created", []),
            "status": result.get("status", "unknown"),
        }
        self._history.append(entry)
        self._save()

    def get_history(self) -> list[dict]:
        """Return full history list."""
        return self._history.copy()

    def get_context_summary(self) -> str:
        """Return a short summary of recent actions for LLM context."""
        if not self._history:
            return ""
        recent = self._history[-5:]
        lines = []
        for h in recent:
            files = ", ".join(h.get("files_created", []))
            line = f"- [{h['timestamp']}] {h['intent'].upper()}: \"{h['transcription'][:60]}…\""
            if files:
                line += f" → {files}"
            lines.append(line)
        return "Recent session actions:\n" + "\n".join(lines)

    def clear(self) -> None:
        """Clear all history."""
        self._history = []
        self._save()

    def _save(self) -> None:
        try:
            MEMORY_FILE.write_text(
                json.dumps(self._history, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
        except Exception:
            pass  # Graceful fail — memory is nice-to-have

    def _load(self) -> None:
        try:
            if MEMORY_FILE.exists():
                data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self._history = data
        except Exception:
            self._history = []
