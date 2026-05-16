"""Clinical Scribe — on-device clinical AI for doctor-patient consultations.

A local-first prototype that captures audio, transcribes with Gemma 4 E4B,
generates SOAP notes, surfaces clinical suggestions during the visit, and
offers a records-aware chat panel grounded with Eka MCP when configured.
"""

__version__ = "0.1.0"

from .server import app  # re-export for `uvicorn clinical_scribe:app`

__all__ = ["app", "__version__"]
