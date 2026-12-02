"""Start Flask and the ingestion worker together using the backend virtual environment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_services.devserver import main

if __name__ == "__main__":
    raise SystemExit(main())
