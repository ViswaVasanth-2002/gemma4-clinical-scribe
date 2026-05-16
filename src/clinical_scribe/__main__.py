"""Console entry point: `clinical-scribe` runs the FastAPI app via uvicorn."""

from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="clinical-scribe",
        description="Run the Clinical Scribe FastAPI server.",
    )
    parser.add_argument("--host", default=os.environ.get("CLINICAL_SCRIBE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CLINICAL_SCRIBE_PORT", "8000")))
    parser.add_argument("--log-level", default="info")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable uvicorn auto-reload (development only).",
    )
    args = parser.parse_args()

    uvicorn.run(
        "clinical_scribe.server:app",
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
