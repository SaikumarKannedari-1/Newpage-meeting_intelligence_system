"""Explicitly download and verify the public vocabulary needed for offline transcript chunking."""

import argparse
import os
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

from ai_services.ingestion.tokenizer import DEFAULT_TOKENIZER_PATH, TOKENIZER_HASH, TOKENIZER_URL


def main() -> None:
    """Install the checksum-pinned vocabulary atomically; runtime preparation never downloads it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_TOKENIZER_PATH)
    path = parser.parse_args().output
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == TOKENIZER_HASH:
        print("Tokenizer asset already verified.")
        return
    with urlopen(TOKENIZER_URL, timeout=30) as response:
        data = response.read(4 * 1024 * 1024)
    if sha256(data).hexdigest() != TOKENIZER_HASH:
        raise RuntimeError("Tokenizer checksum mismatch; refusing to install the asset.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print("Tokenizer asset installed and verified.")


if __name__ == "__main__":
    main()
