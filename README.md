# Clinical Scribe

> An on-device clinical scribe for doctor–patient consultations. Captures audio, transcribes with **Gemma 4 E4B** via **MLX**, produces a **SOAP** note, suggests follow-up questions and a tentative differential during the visit, and ships a **records-aware chatbot** grounded with the **Eka MCP server**. Runs entirely on Apple Silicon; the model never leaves your machine.

---

> [!CAUTION]
> **This is a research prototype, not a medical device.** It is not regulated, not validated for clinical use, and must not be used to make diagnostic or treatment decisions without independent review by a licensed clinician. See the disclaimer at the end of this file.

---

## Features

- **Live transcription** — browser-side Silero VAD chunks speech at natural pauses; each utterance is transcribed by Gemma 4 E4B's native ASR and rendered in real time.
- **SOAP clinical note** — on Stop, the full transcript is turned into a structured `Subjective / Objective / Assessment / Plan` note. Faithful to what was said, with explicit "Not documented." for missing sections.
- **Live clinical suggestions** — every ~30 s a side panel refreshes with up to 5 follow-up questions and up to 5 differential-diagnosis considerations with one-line rationales.
- **Records-aware chat** — drag-and-drop PDF / TXT / Markdown medical records, then chat. The chatbot uses the consultation transcript, the uploaded records, and recent chat turns as context.
- **Eka MCP grounding** *(optional)* — when configured, every chat message also pulls grounded facts from the Indian branded-drug database, treatment-protocol library, and pharmacology details exposed by [`eka_mcp_server`](https://github.com/eka-care/eka_mcp_server). Replies that used grounding show a `🔍 grounded with Eka MCP` source footer.
- **Audio UI polish** — recording button pulses, 5-bar live VU visualizer driven by VAD probability, fade-in animations on transcript lines and SOAP cards.
- **Local-first** — Gemma runs on-device via MLX. The only network calls are the optional Eka MCP grounding lookups.

## Architecture

```
┌─────────────────────────── Browser ───────────────────────────┐         ┌─────────────────── Server (FastAPI + Uvicorn) ───────────────────┐
│                                                                │         │                                                                    │
│   MediaRecorder + AudioWorklet @ 16 kHz                        │         │   /              ←  static/index.html                              │
│       │                                                        │         │   /status        ←  model + Eka MCP status                         │
│       ├─► @ricky0123/vad-web (Silero VAD ONNX, in-browser)     │         │   /ws            ←  WebSocket protocol below                       │
│       │       onSpeechEnd → Float32 PCM utterance              │         │                                                                    │
│       ├─► encode 16-bit mono WAV blob                          │ ──ws──▶ │   Session per WS connection:                                       │
│       ├─► ws.send(blob)                                        │         │     transcript[], documents[], chat_history[]                      │
│       ├─► live transcript line ◀── transcript JSON ──          │ ◀──ws── │                                                                    │
│       ├─► live suggestions panel ◀── suggestions JSON ──       │ ◀──ws── │   mlx-vlm (one process-wide model handle):                         │
│       ├─► SOAP card ◀── note JSON on stop ──                   │ ◀──ws── │     • transcribe_wav_bytes  (audio → text)                         │
│       ├─► drag-drop upload  ── upload_record JSON ──▶          │ ──ws──▶ │     • generate_soap_note    (transcript → SOAP dict)               │
│       └─► chat panel        ── chat JSON ──▶                   │ ──ws──▶ │     • generate_suggestions  (transcript → Q + Dx)                  │
│                             ◀── chat JSON (grounded?) ──       │ ◀──ws── │     • chat_with_context     (transcript + docs + history + Eka)   │
│                                                                │         │                                                                    │
└────────────────────────────────────────────────────────────────┘         │   Optional MCP stdio subprocess (if EKA_CLIENT_ID/SECRET set):     │
                                                                            │     eka_mcp_server ── stdio ──▶ api.eka.care                       │
                                                                            │       tools: indian_branded_drug_search,                           │
                                                                            │              indian_treatment_protocol_search,                     │
                                                                            │              indian_pharmacology_details                           │
                                                                            └────────────────────────────────────────────────────────────────────┘
```

A single `asyncio.Lock` per WS connection serialises calls into the single MLX model instance so ASR, suggestion, SOAP and chat generations queue cleanly without interleaving.

## Requirements

- **macOS on Apple Silicon** — `mlx-vlm` is Apple-Silicon-only. (Adapt to CUDA/transformers if you want; the FastAPI app would only need a different model handle.)
- **Python 3.10+**.
- A modern browser (tested in Chrome and Safari) with microphone access.
- Disk space for the model:
  - `mlx-community/gemma-4-e4b-it-4bit` ≈ 3–4 GB
  - `mlx-community/gemma-4-e4b-it-8bit` ≈ 8 GB (default — better clinical quality)
  - `google/gemma-4-E4B-it` (bf16) ≈ 16 GB

## Install

```bash
git clone <your-fork-url> clinical-scribe
cd clinical-scribe
python -m venv .venv && source .venv/bin/activate
pip install -e .            # core install, ungrounded chat
# or, to enable Eka MCP grounding:
pip install -e ".[eka]"
```

## Run

```bash
clinical-scribe              # binds 127.0.0.1:8000 by default
```

Open <http://127.0.0.1:8000>, grant microphone access, click **Start consultation**.

The first launch downloads the model from Hugging Face (several GB). The terminal logs `Model loaded. Ready.` when the server is serving.

Other knobs:

```bash
clinical-scribe --host 0.0.0.0 --port 9000   # bind on a different interface/port
clinical-scribe --reload                     # uvicorn auto-reload (dev)
```

## Configuration

All optional. Set as environment variables (or in a `.env.local` you `source`). A starter template lives in [`.env.example`](.env.example).

| Variable               | Default                                  | Purpose                                                                 |
|------------------------|------------------------------------------|-------------------------------------------------------------------------|
| `GEMMA4_MODEL_ID`      | `mlx-community/gemma-4-e4b-it-8bit`      | HF repo for the MLX-quantized Gemma 4 E4B model.                        |
| `EKA_CLIENT_ID`        | *(unset → grounding disabled)*           | Eka MCP client ID from <https://console.eka.care>.                      |
| `EKA_CLIENT_SECRET`    | *(unset → grounding disabled)*           | Eka MCP client secret.                                                  |
| `EKA_API_HOST`         | `https://api.eka.care`                   | Override only for staging hosts.                                        |
| `CLINICAL_SCRIBE_HOST` | `127.0.0.1`                              | Bind address.                                                           |
| `CLINICAL_SCRIBE_PORT` | `8000`                                   | Bind port.                                                              |

## Enabling Eka MCP grounding

[Eka MCP](https://www.eka.care/services/introducing-eka-mcp-server-indias-ai-first-medical-knowledge-bridge-for-llms) gives the chatbot grounded access to:

1. **Indian branded drug search** — 500 k+ branded drugs.
2. **Indian treatment protocol search** — 175 conditions, 180 protocols from authoritative Indian publishers.
3. **Indian pharmacology details** — generic compositions per the 2011 National Formulary.

Steps:

1. Sign up at <https://console.eka.care> (or email `ekaconnect@eka.care`). You'll receive a `client_id` and a `client_secret`.
2. Install the optional dependency group: `pip install -e ".[eka]"`.
3. Export your credentials and start:

   ```bash
   export EKA_CLIENT_ID=EC_…
   export EKA_CLIENT_SECRET=eka_…
   clinical-scribe
   ```

4. Watch the server log for `Eka MCP connected. Tools: […]`. The header badge in the UI turns green and the "Ground answers with Eka MCP" toggle becomes interactive. Replies that drew on grounded knowledge will display a `🔍 grounded with Eka MCP` source footer.

If credentials are missing or the subprocess fails, the app gracefully falls back to ungrounded chat — nothing else changes.

## WebSocket protocol

A single `/ws` carries the whole session.

**Client → Server**

| Frame type     | Payload                                                      | Effect                                       |
|----------------|--------------------------------------------------------------|----------------------------------------------|
| binary         | 16-bit mono WAV @ 16 kHz                                     | Transcribe; append to session transcript.    |
| JSON           | `{"action":"reset"}`                                         | Clear transcript, docs, chat history.        |
| JSON           | `{"action":"suggest"}`                                       | Generate suggestions for current transcript. |
| JSON           | `{"action":"finalize"}`                                      | Generate SOAP note for current transcript.   |
| JSON           | `{"action":"upload_record","filename":"…","content_b64":"…"}` | Parse PDF/TXT/MD; store as session document. |
| JSON           | `{"action":"remove_record","filename":"…"}`                  | Drop a document from session.                |
| JSON           | `{"action":"chat","message":"…","use_grounding":true}`       | Generate a context-aware chat reply.         |

**Server → Client**

| Type           | Payload                                                                         |
|----------------|---------------------------------------------------------------------------------|
| `transcript`   | `{type, text}`                                                                  |
| `suggestions`  | `{type, questions:[…], differential:[{condition, rationale}, …]}`               |
| `note`         | `{type, soap:{Subjective, Objective, Assessment, Plan}}`                        |
| `upload_ack`   | `{type, filename, chars, preview}` or `{…, error}`                              |
| `remove_ack`   | `{type, filename}`                                                              |
| `chat`         | `{type, role:"assistant", text, grounded:bool, sources:[…]}`                    |
| `reset_ack`    | `{type}`                                                                        |
| `error`        | `{type, text}`                                                                  |

A health/status endpoint is available at `GET /status` returning model id and Eka MCP state.

## Repo layout

```
clinical-scribe/
├── pyproject.toml
├── README.md
├── LICENSE
├── .env.example
├── .gitignore
└── src/
    └── clinical_scribe/
        ├── __init__.py
        ├── __main__.py             # `clinical-scribe` entry point
        ├── server.py               # FastAPI app, MLX handle, Eka MCP integration
        └── static/
            └── index.html          # entire frontend (vanilla JS + jsdelivr)
```

## Roadmap

- **EHR write-back** — push the generated SOAP note into an EkaScribe / EMR endpoint.
- **Speaker diarization** — separate DR / PT lines instead of single-utterance chunks.
- **Streaming token output** — render chat and SOAP token-by-token for snappier UX.
- **Voice-mode chat** — extend the recording UX to chat-as-voice instead of typing.
- **Image / DICOM support** in the document panel (OCR + multimodal context).
- **Self-hosted ORT WASM** assets so the UI works fully offline (no jsdelivr).

## Limitations

- Gemma 4 E4B accepts audio chunks **up to ~30 seconds**. Browser-side VAD keeps typical utterances well under this; very long monologues will error.
- The 4-bit/8-bit quantized models trade off some clinical reasoning quality vs RAM. For nuanced diagnostic discussions consider the bf16 model on a 32 GB+ machine, or any larger Gemma 4 variant.
- All session state is per WebSocket connection and lives only in memory. There is no persistence and no auth — single-user, local-only by design. Don't expose the server to the open internet.
- Eka MCP results are summarized in the prompt; the model can still hallucinate around them. Always verify against the source.

## Disclaimer

This software is a research prototype intended for educational and developer use only. It is **not** a medical device, is **not** regulated as such, and is **not** validated for clinical diagnosis, treatment, or any patient-care decision. Output produced by this software must be independently verified by a licensed clinician before any clinical action is taken. The authors disclaim all liability arising from any use of this software in a clinical setting.

## License

MIT — see [`LICENSE`](LICENSE).
