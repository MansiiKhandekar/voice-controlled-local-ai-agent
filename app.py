"""
Voice-Controlled Local AI Agent
================================
Main Streamlit application entry point.
"""
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")
import os
print("KEY LOADED:", os.getenv("GROQ_API_KEY"))
import streamlit as st
import json
import os
import time
from datetime import datetime

from src.stt.transcriber import transcribe_audio
from src.intent.classifier import classify_intent
from src.tools.executor import execute_tool
from src.memory.session_memory import SessionMemory

st.set_page_config(
    page_title="ARIA",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed",
)
 
# ─── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
 
* { box-sizing: border-box; }
 
:root {
  --bg: #fafaf9;
  --surface: #ffffff;
  --border: #e5e5e3;
  --border-dark: #d0d0cc;
  --text: #1a1a18;
  --muted: #888884;
  --accent: #2563eb;
  --accent-light: #eff6ff;
  --success: #16a34a;
  --success-light: #f0fdf4;
  --warning: #d97706;
  --warning-light: #fffbeb;
  --error: #dc2626;
  --tag-bg: #f4f4f2;
}
 
html, body, [class*="css"], .stApp {
  background: var(--bg) !important;
  font-family: 'Inter', sans-serif !important;
  color: var(--text) !important;
}
 
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 1rem 4rem !important; max-width: 720px !important; }
 
.aria-header {
  text-align: center;
  padding: 2.5rem 0 2rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 2rem;
}
.aria-logo {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.8rem;
  font-weight: 500;
  letter-spacing: 0.2em;
  color: var(--muted);
  text-transform: uppercase;
  margin-bottom: 0.4rem;
}
.aria-title {
  font-size: 2.4rem;
  font-weight: 600;
  color: var(--text);
  letter-spacing: -0.04em;
}
.aria-sub {
  font-size: 0.875rem;
  color: var(--muted);
  margin-top: 0.3rem;
}
 
.step {
  display: flex;
  gap: 1rem;
  padding: 1rem 0;
  border-bottom: 1px solid var(--border);
  align-items: flex-start;
}
.step:last-child { border-bottom: none; }
.step-num {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  color: var(--muted);
  padding-top: 0.2rem;
  min-width: 20px;
}
.step-label {
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.25rem;
}
.step-value {
  font-size: 0.92rem;
  color: var(--text);
  line-height: 1.5;
}
.step-content { flex: 1; }
 
.tag {
  display: inline-block;
  padding: 0.18rem 0.55rem;
  border-radius: 5px;
  font-size: 0.73rem;
  font-weight: 500;
  background: var(--tag-bg);
  color: var(--text);
  margin-right: 0.25rem;
}
.tag-blue { background: var(--accent-light); color: var(--accent); }
 
.result-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.25rem 1.5rem;
  margin-top: 1.5rem;
}
.result-title {
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted);
  padding-bottom: 0.75rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 0.25rem;
}
 
.confirm-card {
  background: var(--warning-light);
  border: 1px solid #fcd34d;
  border-radius: 10px;
  padding: 1rem 1.25rem;
  margin: 1rem 0;
  font-size: 0.875rem;
}
 
.history-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.55rem 0;
  border-bottom: 1px solid var(--border);
  font-size: 0.83rem;
}
.history-item:last-child { border-bottom: none; }
.history-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.67rem;
  color: var(--muted);
  margin-left: 1rem;
  white-space: nowrap;
}
 
.stButton > button {
  background: var(--text) !important;
  color: #fff !important;
  border: none !important;
  border-radius: 8px !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 0.875rem !important;
  font-weight: 500 !important;
  padding: 0.55rem 1.25rem !important;
  transition: opacity 0.15s !important;
  width: 100%;
}
.stButton > button:hover { opacity: 0.8 !important; }
 
div[data-testid="stFileUploader"] {
  background: var(--surface) !important;
  border: 1.5px dashed var(--border-dark) !important;
  border-radius: 10px !important;
}
 
.stTextArea textarea, .stTextInput input {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 0.9rem !important;
  color: var(--text) !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px #2563eb15 !important;
}
 
.stTabs [data-baseweb="tab-list"] {
  background: var(--tag-bg) !important;
  border-radius: 8px !important;
  padding: 3px !important;
  gap: 2px !important;
  border: none !important;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 6px !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  color: var(--muted) !important;
  padding: 0.3rem 0.85rem !important;
}
.stTabs [aria-selected="true"] {
  background: var(--surface) !important;
  color: var(--text) !important;
  box-shadow: 0 1px 3px rgba(0,0,0,0.07) !important;
}
 
div[data-testid="stExpander"] {
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  background: var(--surface) !important;
}
 
code, pre {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.82rem !important;
  background: var(--tag-bg) !important;
  border: 1px solid var(--border) !important;
  border-radius: 6px !important;
  color: var(--text) !important;
}
 
div[data-baseweb="select"] > div {
  background: var(--surface) !important;
  border-color: var(--border) !important;
  border-radius: 8px !important;
  font-size: 0.875rem !important;
}
 
.stSuccess { background: var(--success-light) !important; border: 1px solid #bbf7d0 !important; border-radius: 8px !important; }
.stError   { background: #fef2f2 !important; border: 1px solid #fecaca !important; border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)
 
# ─── Session State ─────────────────────────────────────────────────────────────
if "memory" not in st.session_state:
    st.session_state.memory = SessionMemory()
if "pending_action" not in st.session_state:
    st.session_state.pending_action = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None
 
memory: SessionMemory = st.session_state.memory
 
# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="aria-header">
  <div class="aria-logo">Voice AI Agent</div>
  <div class="aria-title">ARIA</div>
  <div class="aria-sub">Speak or type a command — ARIA handles the rest</div>
</div>
""", unsafe_allow_html=True)
 
# ─── Settings ─────────────────────────────────────────────────────────────────
with st.expander("⚙️ Settings", expanded=False):
    c1, c2, c3 = st.columns(3)
    with c1:
        stt_backend = st.selectbox("STT", ["Groq (API)", "OpenAI Whisper API", "Local Whisper"], index=0)
    with c2:
        llm_backend = st.selectbox("LLM", ["Groq LLaMA", "Ollama (Local)", "OpenAI GPT-4o-mini"], index=0)
    with c3:
        st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
        confirm_mode = st.toggle("Confirm file ops", value=True)
 
# ─── Input tabs ───────────────────────────────────────────────────────────────
audio_tab, text_tab = st.tabs(["🎤  Audio", "⌨️  Type"])
 
audio_file = None
audio_bytes = None
debug_text = ""
context_text = ""
 
with audio_tab:
    col_a, col_b = st.columns(2)
    with col_a:
        audio_file = st.file_uploader("Upload audio file", type=["wav", "mp3", "m4a", "ogg"], label_visibility="collapsed")
        if audio_file:
            st.audio(audio_file, format=audio_file.type)
    with col_b:
        try:
            from streamlit_mic_recorder import mic_recorder
            audio_bytes = mic_recorder(start_prompt="⏺  Record", stop_prompt="⏹  Stop", key="mic")
        except ImportError:
            st.caption("Install `streamlit-mic-recorder` for live mic.")
 
with text_tab:
    debug_text = st.text_area(
        "Command", placeholder="e.g. Write a Python retry function",
        height=90, label_visibility="collapsed"
    )
 
with st.expander("📄  Add context  ·  optional, used for summarization", expanded=False):
    context_text = st.text_area(
        "Context", height=110, label_visibility="collapsed",
        placeholder="Paste any text you want ARIA to summarize or reference…"
    )
 
st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
run = st.button("Run  →", use_container_width=True)
 
# ─── Confirmation ─────────────────────────────────────────────────────────────
if st.session_state.pending_action and confirm_mode:
    p = st.session_state.pending_action
    st.markdown(f"""
    <div class="confirm-card">
      <strong>Confirm before executing</strong><br>
      <span style="color:#92400e;">Action: <code>{p['action_description']}</code></span>
    </div>""", unsafe_allow_html=True)
    y, n = st.columns(2)
    with y:
        if st.button("✓  Approve", use_container_width=True):
            with st.spinner("Executing…"):
                result = execute_tool(p["intent"], p["transcription"], p["context"], p["extra"])
            result["intent_result"] = p["intent_result"]
            result["transcription"] = p["transcription"]
            st.session_state.last_result = result
            st.session_state.pending_action = None
            memory.add(p["transcription"], p["intent"], result)
            st.rerun()
    with n:
        if st.button("✕  Cancel", use_container_width=True):
            st.session_state.pending_action = None
            st.rerun()
 
# ─── Run logic ────────────────────────────────────────────────────────────────
if run:
    transcription = ""
    error_msg = None
 
    if debug_text.strip():
        transcription = debug_text.strip()
    elif audio_file:
        with st.spinner("Transcribing…"):
            try:
                transcription, _ = transcribe_audio(audio_file.read(), audio_file.name, backend=stt_backend)
            except Exception as e:
                error_msg = str(e)
    elif audio_bytes:
        with st.spinner("Transcribing…"):
            try:
                transcription, _ = transcribe_audio(audio_bytes["bytes"], "recording.wav", backend=stt_backend)
            except Exception as e:
                error_msg = str(e)
    else:
        error_msg = "Please upload audio, record, or type a command."
 
    if error_msg:
        st.error(error_msg)
    elif transcription:
        with st.spinner("Understanding intent…"):
            try:
                intent_result = classify_intent(transcription, memory.get_context_summary(), backend=llm_backend)
            except Exception as e:
                intent_result = {"intent": "general_chat", "confidence": 0.5, "reasoning": str(e), "sub_intents": []}
 
        intent = intent_result.get("intent", "general_chat")
 
        if intent in ["create_file", "write_code"] and confirm_mode:
            st.session_state.pending_action = {
                "transcription": transcription,
                "intent": intent,
                "intent_result": intent_result,
                "context": context_text,
                "extra": {"context_text": context_text},
                "action_description": f"{intent.replace('_',' ')} · \"{transcription[:50]}…\""
            }
            st.session_state.last_result = {
                "transcription": transcription,
                "intent_result": intent_result,
                "status": "awaiting_confirmation",
            }
        else:
            with st.spinner("Executing…"):
                result = execute_tool(intent, transcription, context_text, {"context_text": context_text})
            result["intent_result"] = intent_result
            result["transcription"] = transcription
            st.session_state.last_result = result
            memory.add(transcription, intent, result)
        st.rerun()
 
# ─── Results display ──────────────────────────────────────────────────────────
if st.session_state.last_result:
    r = st.session_state.last_result
    transcription = r.get("transcription", "")
    intent_result = r.get("intent_result", {})
    intent = intent_result.get("intent", "unknown")
    confidence = intent_result.get("confidence", 0)
    sub_intents = intent_result.get("sub_intents", [])
    status = r.get("status", "success")
 
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown('<div class="result-title">Pipeline output</div>', unsafe_allow_html=True)
 
    # 01 Transcription
    st.markdown(f"""
    <div class="step">
      <div class="step-num">01</div>
      <div class="step-content">
        <div class="step-label">Transcription</div>
        <div class="step-value">"{transcription}"</div>
      </div>
    </div>""", unsafe_allow_html=True)
 
    # 02 Intent
    sub_tags = "".join([f'<span class="tag">{s.replace("_"," ")}</span>' for s in sub_intents])
    st.markdown(f"""
    <div class="step">
      <div class="step-num">02</div>
      <div class="step-content">
        <div class="step-label">Intent</div>
        <div class="step-value">
          <span class="tag tag-blue">{intent.replace("_"," ")}</span>{sub_tags}
          <span style="color:#888884;font-size:0.78rem;margin-left:0.4rem;">{confidence*100:.0f}% confident</span>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)
 
    # 03 Action
    if status == "awaiting_confirmation":
        st.markdown("""
        <div class="step">
          <div class="step-num">03</div>
          <div class="step-content">
            <div class="step-label">Action</div>
            <div class="step-value" style="color:#d97706;">Waiting for approval above…</div>
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        action = r.get("action_taken", "")
        files = r.get("files_created", [])
        files_html = "  ·  ".join([f"<code>{f}</code>" for f in files])
 
        st.markdown(f"""
        <div class="step">
          <div class="step-num">03</div>
          <div class="step-content">
            <div class="step-label">Action</div>
            <div class="step-value">{action} {files_html}</div>
          </div>
        </div>""", unsafe_allow_html=True)
 
        output = r.get("output", "")
        output_type = r.get("output_type", "text")
 
        if output:
            st.markdown("""
            <div class="step">
              <div class="step-num">04</div>
              <div class="step-content">
                <div class="step-label">Output</div>
              </div>
            </div>""", unsafe_allow_html=True)
            if output_type == "code":
                st.code(output, language=r.get("language", "python"))
            else:
                st.markdown(output)
 
        if status == "success":
            st.success("Done ✓")
        elif status == "error":
            st.error(r.get("error", "Something went wrong"))
 
    st.markdown('</div>', unsafe_allow_html=True)
 
    # History
    history = memory.get_history()
    if len(history) > 0:
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        with st.expander(f"History  ·  {len(history)} commands", expanded=False):
            for item in reversed(history[-10:]):
                st.markdown(f"""
                <div class="history-item">
                  <span style="color:var(--text)">{item.get('transcription','')[:65]}</span>
                  <span class="history-tag">{item.get('intent','').replace('_',' ')}  ·  {item.get('timestamp','')}</span>
                </div>""", unsafe_allow_html=True)
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            if st.button("Clear history", use_container_width=False):
                memory.clear()
                st.session_state.last_result = None
                st.rerun()