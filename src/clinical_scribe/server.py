"""Gemma 4 E4B clinical-scribe backend.

WebSocket-driven session:
- Binary frames        → WAV utterance → ASR → appended to session transcript.
- {action:"reset"}     → clears session state for a new consultation.
- {action:"suggest"}   → suggested follow-up questions + tentative differential.
- {action:"finalize"}  → structured SOAP clinical note for the whole transcript.
- {action:"upload_record", filename, content_b64} → parse PDF/TXT/MD into session.documents.
- {action:"remove_record", filename}              → drop a document from session.
- {action:"chat", message} → contextualized reply using transcript + documents.

All inferences share a single mlx-vlm model instance; per-connection asyncio.Lock
serializes calls so concurrent VAD chunks, suggestion polls, and chat messages queue.

Informational tool only — not a medical device, not validated for diagnostic use.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import mimetypes
import os
import re
import sys
import tempfile
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template


MODEL_ID = os.environ.get("GEMMA4_MODEL_ID", "mlx-community/gemma-4-e4b-it-8bit")

# Eka MCP — grounded answers from Indian drug DB + treatment protocols.
# Get credentials from https://console.eka.care or email ekaconnect@eka.care.
EKA_CLIENT_ID = os.environ.get("EKA_CLIENT_ID")
EKA_CLIENT_SECRET = os.environ.get("EKA_CLIENT_SECRET")
EKA_API_HOST = os.environ.get("EKA_API_HOST", "https://api.eka.care")
EKA_GROUNDING_SNIPPET_CAP = 2500  # cap chars per tool result injected into prompt

# .mjs MIME registration — needed so StaticFiles serves ORT's ES-module wasm loaders correctly,
# in case we ever pivot to self-hosting them.
mimetypes.add_type("application/javascript", ".mjs")

ASR_PROMPT = (
    "Transcribe the following speech segment in its original language. "
    "Follow these specific instructions for formatting the answer:\n"
    "* Only output the transcription, with no newlines.\n"
    "* When transcribing numbers, write the digits, i.e. write 1.7 and not "
    "one point seven, and write 3 instead of three."
)

SOAP_PROMPT_TEMPLATE = (
    "You are a medical scribe assistant. The following is a transcript of a "
    "consultation between a doctor (DR) and a patient (PT). Produce a structured "
    "SOAP clinical note. Stay strictly faithful to what was said — do not invent "
    "exam findings, vitals, or history that are not present. If a section has no "
    "evidence in the transcript, write 'Not documented.'\n\n"
    "Transcript:\n{transcript}\n\n"
    "Write the note in exactly this format and nothing else:\n"
    "**Subjective:** <chief complaint, HPI, ROS in patient's words>\n"
    "**Objective:** <exam findings, vitals, measurements mentioned>\n"
    "**Assessment:** <clinical impression / problem list>\n"
    "**Plan:** <orders, prescriptions, follow-up, patient education>"
)

SUGGESTIONS_PROMPT_TEMPLATE = (
    "You are a clinical decision-support assistant. The following is a partial "
    "transcript of an ongoing doctor-patient consultation. Provide two short "
    "lists to help the doctor:\n"
    "(a) up to 5 specific follow-up questions to clarify the case,\n"
    "(b) up to 5 differential diagnoses to consider, each with a brief rationale.\n"
    "These are educational suggestions only, not a diagnosis.\n\n"
    "Transcript so far:\n{transcript}\n\n"
    "Reply in exactly this format and nothing else:\n"
    "Follow-up questions:\n"
    "- <question>\n"
    "- <question>\n\n"
    "Differential considerations:\n"
    "- <condition> — <one-line rationale>\n"
    "- <condition> — <one-line rationale>"
)

CHAT_SYSTEM = (
    "You are a clinical knowledge assistant for a doctor. You answer two kinds of questions:\n"
    "1. Questions about the patient currently in front of the doctor — if a consultation "
    "transcript or uploaded records are provided below, treat them as the primary source "
    "and cite them as 'transcript' or by document name.\n"
    "2. General medical questions — pharmacology, dosing, drug interactions, treatment "
    "protocols, differential diagnosis, mechanisms, guidelines, etc. Use the 'Eka MCP "
    "grounded knowledge' block when it is present and cite '(Eka MCP)'. If no patient "
    "context is provided, simply answer the general question.\n"
    "Style: concise, clinically precise, flag uncertainty. Educational only — never give "
    "a definitive diagnosis; recommend appropriate workup or specialist referral when warranted."
)

# Per-document text injected into chat context is capped to keep prompts manageable.
DOC_TEXT_CAP = 5000
TRANSCRIPT_CAP = 12000
CHAT_HISTORY_TURNS = 8

STATIC_DIR = Path(__file__).parent / "static"

log = logging.getLogger("gemma4_clinical")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


class ModelHandle:
    model = None
    processor = None


class EkaHandle:
    """Holds the live MCP ClientSession to eka_mcp_server. Populated in lifespan."""
    session = None              # mcp.ClientSession or None
    tools: dict[str, Any] = {}  # tool_name -> Tool definition
    drug_tool: str | None = None
    protocol_tool: str | None = None
    pharma_tool: str | None = None
    enabled: bool = False
    status_message: str = "disabled (no EKA_CLIENT_ID / EKA_CLIENT_SECRET)"


@dataclass
class Document:
    filename: str
    text: str


@dataclass
class Session:
    transcript: list[str] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)
    chat_history: list[dict] = field(default_factory=list)  # {role, content}

    def append_utterance(self, line: str) -> None:
        line = line.strip()
        if line:
            self.transcript.append(line)

    def transcript_text(self) -> str:
        return "\n".join(self.transcript)

    def add_document(self, doc: Document) -> None:
        # replace by filename if it already exists
        self.documents = [d for d in self.documents if d.filename != doc.filename]
        self.documents.append(doc)

    def remove_document(self, filename: str) -> None:
        self.documents = [d for d in self.documents if d.filename != filename]

    def reset(self) -> None:
        self.transcript.clear()
        self.documents.clear()
        self.chat_history.clear()


# --- document parsing --------------------------------------------------------

def parse_document(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:
            return "[pypdf not installed]"
        reader = PdfReader(io.BytesIO(data))
        out = []
        for page in reader.pages:
            try:
                out.append(page.extract_text() or "")
            except Exception:
                continue
        return "\n".join(out).strip()
    if name.endswith((".txt", ".md", ".markdown")):
        try:
            return data.decode("utf-8", errors="replace").strip()
        except Exception:
            return ""
    # default: try utf-8
    try:
        return data.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


# --- inference wrappers ------------------------------------------------------

def _extract_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    for attr in ("text", "output", "content"):
        if hasattr(result, attr):
            value = getattr(result, attr)
            if isinstance(value, str):
                return value
    return str(result)


def transcribe_wav_bytes(wav_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav_bytes)
        path = f.name
    try:
        prompt = apply_chat_template(
            ModelHandle.processor, ModelHandle.model.config, ASR_PROMPT, num_audios=1
        )
        result = generate(
            model=ModelHandle.model,
            processor=ModelHandle.processor,
            prompt=prompt,
            audio=[path],
            max_tokens=512,
            temperature=0.0,
            verbose=False,
        )
        return _extract_text(result).strip()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _text_generate(user_text: str, max_tokens: int, temperature: float, top_p: float = 0.9) -> str:
    prompt = apply_chat_template(
        ModelHandle.processor, ModelHandle.model.config, user_text, num_audios=0
    )
    result = generate(
        model=ModelHandle.model,
        processor=ModelHandle.processor,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        verbose=False,
    )
    return _extract_text(result).strip()


def generate_soap_note(transcript: str) -> dict[str, str]:
    text = _text_generate(
        SOAP_PROMPT_TEMPLATE.format(transcript=transcript[:TRANSCRIPT_CAP]),
        max_tokens=900,
        temperature=0.2,
    )
    return _parse_soap(text)


def _parse_soap(text: str) -> dict[str, str]:
    labels = ["Subjective", "Objective", "Assessment", "Plan"]
    pattern = r"\*{0,2}\s*(" + "|".join(labels) + r")\s*:\s*\*{0,2}"
    parts = re.split(pattern, text, flags=re.IGNORECASE)
    note: dict[str, str] = {k: "" for k in labels}
    for i in range(1, len(parts) - 1, 2):
        key = parts[i].strip().title()
        body = parts[i + 1].strip()
        body = re.sub(
            r"\*{0,2}\s*(Subjective|Objective|Assessment|Plan)\s*:.*$",
            "",
            body,
            flags=re.IGNORECASE | re.DOTALL,
        ).strip()
        if key in note:
            note[key] = body
    if not any(note.values()):
        note["Subjective"] = text
    return note


def generate_suggestions(transcript: str) -> dict[str, list]:
    text = _text_generate(
        SUGGESTIONS_PROMPT_TEMPLATE.format(transcript=transcript[:TRANSCRIPT_CAP]),
        max_tokens=600,
        temperature=0.4,
        top_p=0.95,
    )
    return _parse_suggestions(text)


def _parse_suggestions(text: str) -> dict[str, list]:
    questions: list[str] = []
    differential: list[dict[str, str]] = []
    section = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("follow-up question"):
            section = "q"
            continue
        if low.startswith("differential"):
            section = "d"
            continue
        if not line.startswith(("-", "*", "•")) and not re.match(r"^\d+[.)]\s", line):
            continue
        item = re.sub(r"^[-*•\d.)\s]+", "", line).strip()
        if not item:
            continue
        if section == "q":
            questions.append(item)
        elif section == "d":
            if "—" in item:
                cond, rat = item.split("—", 1)
            elif " - " in item:
                cond, rat = item.split(" - ", 1)
            elif ":" in item:
                cond, rat = item.split(":", 1)
            else:
                cond, rat = item, ""
            differential.append({"condition": cond.strip(), "rationale": rat.strip()})
    return {"questions": questions[:5], "differential": differential[:5]}


def chat_with_context(session: Session, user_message: str, grounding_text: str = "") -> str:
    """Build a single-shot prompt that bundles all session context plus chat history."""
    parts = [CHAT_SYSTEM, ""]

    if grounding_text:
        parts.append("=== EKA MCP GROUNDED KNOWLEDGE ===")
        parts.append("Use the following retrieved facts when they are directly relevant. "
                     "Cite as 'Eka MCP' when you do.")
        parts.append(grounding_text)
        parts.append("")

    transcript = session.transcript_text().strip()
    if transcript:
        parts.append("=== CONSULTATION TRANSCRIPT ===")
        parts.append(transcript[:TRANSCRIPT_CAP])
        if len(transcript) > TRANSCRIPT_CAP:
            parts.append("[…transcript truncated]")
        parts.append("")

    if session.documents:
        for doc in session.documents:
            parts.append(f"=== DOCUMENT: {doc.filename} ===")
            parts.append(doc.text[:DOC_TEXT_CAP])
            if len(doc.text) > DOC_TEXT_CAP:
                parts.append("[…document truncated]")
            parts.append("")

    history = session.chat_history[-(CHAT_HISTORY_TURNS * 2):]
    if history:
        parts.append("=== RECENT CONVERSATION ===")
        for turn in history:
            role = "Doctor" if turn["role"] == "user" else "Assistant"
            parts.append(f"{role}: {turn['content']}")
        parts.append("")

    parts.append(f"Doctor: {user_message}")
    parts.append("Assistant:")

    user_text = "\n".join(parts)
    return _text_generate(user_text, max_tokens=700, temperature=0.4, top_p=0.95)


# --- Eka MCP grounding -------------------------------------------------------

def _find_tool_by_keywords(tools, keywords):
    """Return the first tool whose name matches any keyword; fall back to description.
    Two-pass so that a name match always wins over a description match in another tool."""
    for t in tools:
        if any(kw in t.name.lower() for kw in keywords):
            return t.name
    for t in tools:
        if any(kw in (t.description or "").lower() for kw in keywords):
            return t.name
    return None


def _format_tool_result(result) -> str:
    """Flatten an mcp CallToolResult into a string."""
    pieces: list[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            pieces.append(text)
        else:
            pieces.append(str(item))
    return "\n".join(pieces).strip()


def _string_arg_name(tool) -> str | None:
    """Find the first string-type parameter in the tool's input schema (defensive fallback)."""
    schema = getattr(tool, "inputSchema", None) or {}
    props = schema.get("properties", {}) or {}
    # prefer common query names if they exist
    for preferred in ("query", "search", "name", "text", "term", "drug", "condition"):
        if preferred in props and (props[preferred] or {}).get("type") == "string":
            return preferred
    for name, spec in props.items():
        if (spec or {}).get("type") == "string":
            return name
    return None


async def _call_eka_tool(tool_name: str | None, query: str) -> str:
    if not tool_name or not EkaHandle.session:
        return ""
    tool = EkaHandle.tools.get(tool_name)
    if tool is None:
        return ""
    arg_name = _string_arg_name(tool)
    if arg_name is None:
        return ""
    try:
        result = await asyncio.wait_for(
            EkaHandle.session.call_tool(tool_name, {arg_name: query}),
            timeout=15.0,
        )
    except Exception as exc:
        log.warning("Eka tool %s failed: %s", tool_name, exc)
        return ""
    return _format_tool_result(result)[:EKA_GROUNDING_SNIPPET_CAP]


async def fetch_eka_grounding(query: str) -> tuple[str, list[str]]:
    """Run drug + protocol lookups in parallel. Returns (combined_text, sources_used)."""
    if not EkaHandle.enabled:
        return "", []
    tasks = []
    labels = []
    if EkaHandle.drug_tool:
        tasks.append(_call_eka_tool(EkaHandle.drug_tool, query)); labels.append("Indian drug database")
    if EkaHandle.protocol_tool:
        tasks.append(_call_eka_tool(EkaHandle.protocol_tool, query)); labels.append("Indian treatment protocols")
    if EkaHandle.pharma_tool:
        tasks.append(_call_eka_tool(EkaHandle.pharma_tool, query)); labels.append("Indian pharmacology")
    if not tasks:
        return "", []
    results = await asyncio.gather(*tasks, return_exceptions=False)
    blocks = []
    used = []
    for label, text in zip(labels, results):
        if text:
            blocks.append(f"--- {label} ---\n{text}")
            used.append(label)
    return "\n\n".join(blocks), used


# --- FastAPI app -------------------------------------------------------------

async def _setup_eka_mcp(stack: AsyncExitStack) -> None:
    """Spawn eka_mcp_server as a stdio subprocess and connect an MCP ClientSession."""
    if not (EKA_CLIENT_ID and EKA_CLIENT_SECRET):
        log.info("Eka MCP: %s", EkaHandle.status_message)
        return
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as exc:
        EkaHandle.status_message = f"disabled (mcp package not installed: {exc})"
        log.warning("Eka MCP: %s", EkaHandle.status_message)
        return

    # Locate eka_mcp_server binary inside the active venv first; fall back to PATH.
    eka_bin = Path(sys.prefix) / "bin" / "eka_mcp_server"
    command = str(eka_bin) if eka_bin.exists() else "eka_mcp_server"

    params = StdioServerParameters(
        command=command,
        args=[
            "--eka-api-host", EKA_API_HOST,
            "--client-id", EKA_CLIENT_ID,
            "--client-secret", EKA_CLIENT_SECRET,
        ],
    )
    try:
        read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await asyncio.wait_for(session.initialize(), timeout=30.0)
        tools_resp = await session.list_tools()
        tools = list(tools_resp.tools)
        EkaHandle.session = session
        EkaHandle.tools = {t.name: t for t in tools}
        EkaHandle.drug_tool = _find_tool_by_keywords(tools, ["drug"])
        EkaHandle.protocol_tool = _find_tool_by_keywords(tools, ["protocol", "guideline", "treatment"])
        EkaHandle.pharma_tool = _find_tool_by_keywords(tools, ["pharmac"])
        EkaHandle.enabled = True
        EkaHandle.status_message = "connected"
        log.info("Eka MCP connected. Tools: %s", [t.name for t in tools])
        log.info("  drug_tool=%s  protocol_tool=%s  pharma_tool=%s",
                 EkaHandle.drug_tool, EkaHandle.protocol_tool, EkaHandle.pharma_tool)
    except Exception as exc:
        EkaHandle.status_message = f"failed to connect: {exc}"
        log.exception("Eka MCP setup failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading mlx-vlm model %s (may download on first run)…", MODEL_ID)
    ModelHandle.model, ModelHandle.processor = await asyncio.to_thread(load, MODEL_ID)
    log.info("Model loaded. Ready.")
    async with AsyncExitStack() as stack:
        await _setup_eka_mcp(stack)
        yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/status")
async def status_endpoint():
    return {
        "model": MODEL_ID,
        "eka": {
            "enabled": EkaHandle.enabled,
            "status": EkaHandle.status_message,
            "tools": list(EkaHandle.tools.keys()) if EkaHandle.enabled else [],
            "mapped": {
                "drug": EkaHandle.drug_tool,
                "protocol": EkaHandle.protocol_tool,
                "pharma": EkaHandle.pharma_tool,
            },
        },
    }


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    lock = asyncio.Lock()
    session = Session()
    log.info("client connected")
    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            # ----- audio binary frames -----
            if "bytes" in msg and msg["bytes"] is not None:
                wav_bytes = msg["bytes"]
                async with lock:
                    text = await _safe_run(transcribe_wav_bytes, wav_bytes, label="transcribe")
                if isinstance(text, str) and text and not text.startswith("[transcribe error"):
                    session.append_utterance(text)
                await websocket.send_text(json.dumps({"type": "transcript", "text": text}))
                continue

            # ----- JSON control frames -----
            if "text" in msg and msg["text"] is not None:
                try:
                    payload = json.loads(msg["text"])
                except json.JSONDecodeError:
                    log.warning("ignoring non-JSON text frame")
                    continue

                action = payload.get("action")

                if action == "reset":
                    session.reset()
                    await websocket.send_text(json.dumps({"type": "reset_ack"}))
                    continue

                if action == "suggest":
                    transcript = session.transcript_text()
                    if not transcript:
                        continue
                    async with lock:
                        suggestions = await _safe_run(generate_suggestions, transcript, label="suggest")
                    if isinstance(suggestions, dict):
                        await websocket.send_text(json.dumps({"type": "suggestions", **suggestions}))
                    else:
                        await websocket.send_text(json.dumps({"type": "error", "text": str(suggestions)}))
                    continue

                if action in ("finalize", "summarize"):
                    transcript = session.transcript_text()
                    if not transcript:
                        await websocket.send_text(json.dumps({
                            "type": "note",
                            "soap": {"Subjective": "(no transcript captured)", "Objective": "", "Assessment": "", "Plan": ""},
                        }))
                        continue
                    async with lock:
                        note = await _safe_run(generate_soap_note, transcript, label="soap")
                    if isinstance(note, dict):
                        await websocket.send_text(json.dumps({"type": "note", "soap": note}))
                    else:
                        await websocket.send_text(json.dumps({"type": "error", "text": str(note)}))
                    continue

                if action == "upload_record":
                    filename = (payload.get("filename") or "untitled").strip()
                    content_b64 = payload.get("content_b64") or ""
                    try:
                        data = base64.b64decode(content_b64)
                    except Exception as e:
                        await websocket.send_text(json.dumps({"type": "error", "text": f"upload decode failed: {e}"}))
                        continue
                    text = parse_document(filename, data)
                    if not text:
                        await websocket.send_text(json.dumps({
                            "type": "upload_ack",
                            "filename": filename,
                            "chars": 0,
                            "error": "could not extract any text from this file",
                        }))
                        continue
                    session.add_document(Document(filename=filename, text=text))
                    await websocket.send_text(json.dumps({
                        "type": "upload_ack",
                        "filename": filename,
                        "chars": len(text),
                        "preview": text[:240],
                    }))
                    continue

                if action == "remove_record":
                    filename = (payload.get("filename") or "").strip()
                    session.remove_document(filename)
                    await websocket.send_text(json.dumps({"type": "remove_ack", "filename": filename}))
                    continue

                if action == "chat":
                    message = (payload.get("message") or "").strip()
                    if not message:
                        continue
                    use_grounding = bool(payload.get("use_grounding", True))
                    session.chat_history.append({"role": "user", "content": message})

                    grounding_text = ""
                    sources_used: list[str] = []
                    if use_grounding and EkaHandle.enabled:
                        grounding_text, sources_used = await fetch_eka_grounding(message)

                    async with lock:
                        reply = await _safe_run(
                            chat_with_context, session, message, grounding_text, label="chat"
                        )
                    if isinstance(reply, str):
                        session.chat_history.append({"role": "assistant", "content": reply})
                        await websocket.send_text(json.dumps({
                            "type": "chat",
                            "role": "assistant",
                            "text": reply,
                            "grounded": bool(sources_used),
                            "sources": sources_used,
                        }))
                    else:
                        await websocket.send_text(json.dumps({"type": "error", "text": str(reply)}))
                    continue

                log.warning("unknown action %r", action)
    except WebSocketDisconnect:
        pass
    finally:
        log.info("client disconnected")


async def _safe_run(fn, *args, label: str):
    try:
        return await asyncio.to_thread(fn, *args)
    except Exception as exc:
        log.exception("%s failed", label)
        return f"[{label} error: {exc}]"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
