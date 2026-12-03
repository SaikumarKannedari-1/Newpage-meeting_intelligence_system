"""Expose the ASGI application as ``app.main:app`` for ``uvicorn app.main:app --host 0.0.0.0 --port 5000``.

Run it from the ai-services directory. The implementation lives in ``ai_services.main``; this shim
only adds ``src`` to the import path so no ``--app-dir`` or ``PYTHONPATH`` is needed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_services.main import app

__all__ = ["app"]
