# 🎙️ ARIA — Autonomous Reasoning & Interaction Agent

> A voice-controlled local AI agent that transcribes audio, classifies intent, executes local tools, and displays the full pipeline in a polished UI.

![ARIA Demo](https://img.shields.io/badge/status-production--ready-6af7c8?style=flat-square&labelColor=0a0a0f)
![Python](https://img.shields.io/badge/python-3.10%2B-7c6af7?style=flat-square&labelColor=0a0a0f)
![Streamlit](https://img.shields.io/badge/streamlit-1.35%2B-f76a8a?style=flat-square&labelColor=0a0a0f)
![License](https://img.shields.io/badge/license-MIT-6b6b8a?style=flat-square&labelColor=0a0a0f)

---

## 📋 Table of Contents

- [Demo](#demo)
- [Features](#features)
- [Architecture](#architecture)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Supported Intents](#supported-intents)
- [Bonus Features](#bonus-features)
- [Model Choices & Rationale](#model-choices--rationale)
- [Hardware Notes](#hardware-notes)
- [Project Structure](#project-structure)

---

## 🎬 Demo

**Video Demo:** https://youtu.be/0xzyGfOA7s4

**Article:** https://medium.com/@officiallymansikhandekar/building-aria-a-voice-controlled-local-ai-agent-from-scratch-26f7c889560c

---

## ✨ Features

| Feature | Status |
|---|---|
| 🎤 Audio file upload (.wav, .mp3, .m4a, .ogg) | ✅ |
| 🎙️ Live microphone recording | ✅ |
| 🔊 STT via Groq Whisper-large-v3 (default) | ✅ |
| 🔊 STT via OpenAI Whisper-1 (fallback) | ✅ |
| 🔊 STT via local HuggingFace Whisper (CPU/GPU) | ✅ |
| 🧠 Intent classification via LLaMA 3.3 70B (Groq) | ✅ |
| 🧠 Intent classification via Ollama (local) | ✅ |
| 📁 File creation tool | ✅ |
| 💻 Code generation + file save tool | ✅ |
| 📝 Text summarization tool | ✅ |
| 💬 General chat tool | ✅ |
| **🔀 Compound commands (multiple intents)** | ✅ BONUS |
| **✋ Human-in-the-Loop confirmation** | ✅ BONUS |
| **🧩 Graceful degradation on errors** | ✅ BONUS |
| **🧠 Persistent session memory** | ✅ BONUS |
| **📊 Session statistics dashboard** | ✅ BONUS |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        ARIA Pipeline                            │
│                                                                 │
│  ┌──────────┐    ┌──────────┐    ┌───────────────┐    ┌──────┐ │
│  │  Audio   │───▶│   STT    │───▶│    Intent     │───▶│ Tool │ │
│  │  Input   │    │ Whisper  │    │ Classifier    │    │ Exec │ │
│  │(mic/file)│    │  (Groq)  │    │(LLaMA 3.3 70B)│    │      │ │
│  └──────────┘    └──────────┘    └───────────────┘    └──────┘ │
│                       │                  │                │     │
│                  Transcription      JSON Intent       Tool Result│
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                  Streamlit UI                            │   │
│  │  • Live pipeline display  • Human-in-the-Loop confirm  │   │
│  │  • Session memory sidebar • Compound command support   │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### Component Breakdown

| Component | File | Responsibility |
|---|---|---|
| **App** | `app.py` | Streamlit UI, session state, routing |
| **STT** | `src/stt/transcriber.py` | Audio → text (multi-backend) |
| **Intent** | `src/intent/classifier.py` | Text → structured intent JSON |
| **Executor** | `src/tools/executor.py` | Intent → tool execution + output |
| **Memory** | `src/memory/session_memory.py` | Persistent session history |

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com/) (free — used for both STT and LLM)
- Git

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/aria-voice-agent.git
cd aria-voice-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
# or
venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📖 Usage

### Basic Flow

1. **Upload an audio file** or **record from your microphone**
2. Click **⚡ Execute Command**
3. ARIA will:
   - Transcribe your audio
   - Classify your intent
   - Ask for confirmation (if Human-in-the-Loop is enabled)
   - Execute the appropriate tool
   - Display results in the pipeline view

### Text Debug Mode

Not ready to use audio? Use the **⌨️ Text Input** tab to type commands directly. This bypasses STT and is great for testing.

### Example Commands

| Say... | ARIA Does... |
|---|---|
| "Create a Python file with a retry function" | Generates retry code, saves `generated_TIMESTAMP.py` |
| "Make a file called notes.txt" | Creates `output/notes.txt` |
| "Summarize this text and save it to summary.txt" | Compound: summarizes + saves file |
| "What is the difference between REST and GraphQL?" | General chat response |
| "Write a JavaScript debounce function" | Generates JS code, saves to output/ |

---

## 🎯 Supported Intents

| Intent | Trigger Words | Action |
|---|---|---|
| `create_file` | "create", "make a file", "new file" | Creates file in `output/` |
| `write_code` | "write", "generate", "code", "function", "script" | Generates + saves code |
| `summarize_text` | "summarize", "summary", "tldr" | Summarizes pasted context |
| `general_chat` | Everything else | LLM Q&A response |
| `compound` | Multiple intent signals in one command | Chains tools in sequence |

---

## 🌟 Bonus Features

### 🔀 Compound Commands

ARIA can handle multiple intents in a single voice command:

> *"Summarize this article and save it to article_summary.txt"*

The classifier returns `compound` intent with `sub_intents: ["summarize_text", "create_file"]`, and the executor chains them.

### ✋ Human-in-the-Loop

Enable the **Human-in-the-Loop** toggle in Settings to get a confirmation prompt before any file operation. This prevents accidental writes.

### 🧩 Graceful Degradation

- If STT fails → clear error with retry prompt
- If LLM returns malformed JSON → fallback to `general_chat`
- If no API key is set → descriptive error with setup instructions
- If audio is unintelligible → low-confidence flag shown in UI

### 🧠 Session Memory

All commands are logged to `memory/session.json` and shown in the sidebar. Recent actions are injected as context into the intent classifier for better accuracy across multi-turn conversations.

---

## 🤖 Model Choices & Rationale

### STT: Groq Whisper-large-v3 (Default)

**Why:** Whisper-large-v3 running on Groq's custom LPU hardware achieves **~2-3x realtime** transcription speed — a 10-second clip transcribes in ~1-2 seconds. Accuracy matches or exceeds OpenAI's API.

**Local alternative:** `openai/whisper-base` via HuggingFace Transformers. Accurate but slow on CPU (~20-30s for a 10s clip). Enabled with the "Local Whisper" backend option.

**Why not wav2vec?** wav2vec2 lacks multilingual support and underperforms Whisper on noisy/conversational audio.

### LLM: LLaMA 3.3 70B via Groq (Default)

**Why:** LLaMA 3.3 70B returns structured JSON reliably, understands compound commands, and runs in ~0.5s on Groq's infrastructure. Response format is enforced with `response_format: {"type": "json_object"}`.

**Local alternative:** Ollama with `llama3` (8B). Good for privacy — all inference stays on-device. Response time: 3-10s on modern hardware.

### Model Benchmark (Empirical)

| Task | Model | Speed | Accuracy |
|---|---|---|---|
| STT | Groq Whisper-large-v3 | ~1.2s | ⭐⭐⭐⭐⭐ |
| STT | Local Whisper-base (CPU) | ~25s | ⭐⭐⭐⭐ |
| STT | OpenAI Whisper-1 | ~2s | ⭐⭐⭐⭐⭐ |
| Intent | LLaMA 3.3 70B (Groq) | ~0.5s | ⭐⭐⭐⭐⭐ |
| Intent | Llama3 8B (Ollama) | ~5s | ⭐⭐⭐⭐ |
| Intent | GPT-4o-mini | ~1.5s | ⭐⭐⭐⭐⭐ |

---

## 🖥️ Hardware Notes

**Why API-based STT instead of local-only?**

Running Whisper-large-v3 locally requires:
- **GPU:** ~4GB VRAM minimum (RTX 3060+)
- **CPU fallback:** ~25-30 seconds per 10-second clip — unusable in practice

Groq's API is free-tier, extremely fast (LPU hardware), and dramatically improves UX. This is documented as an intentional architectural choice, not a limitation.

For teams requiring fully local deployment, the "Local Whisper" backend uses `openai/whisper-base` via HuggingFace Transformers and falls back to Groq automatically if the model fails to load.

---

## 📁 Project Structure

```
aria-voice-agent/
├── app.py                          # Main Streamlit application
├── requirements.txt
├── .env.example                    # API key template
├── README.md
│
├── src/
│   ├── stt/
│   │   └── transcriber.py          # Multi-backend STT
│   ├── intent/
│   │   └── classifier.py           # LLM intent classification
│   ├── tools/
│   │   └── executor.py             # Tool dispatch + execution
│   └── memory/
│       └── session_memory.py       # Persistent session memory
│
├── output/                         # ← All generated files saved here
│   └── .gitkeep
│
└── memory/
    └── session.json                # Session history (auto-generated)
```

---

## 🔐 Safety

All file operations are **sandboxed to the `output/` directory**. The executor sanitizes filenames using `Path(filename).name` to prevent directory traversal attacks. No file can be written outside `output/` regardless of what the user says.

---

## 📄 License

MIT — free to use, fork, and extend.

---

*Built with ❤️ for the Mem0 AI/ML Engineering Intern Assignment*
