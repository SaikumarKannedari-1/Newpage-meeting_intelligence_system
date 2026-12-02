"""Load a checksum-verified embedding tokenizer from local assets without runtime downloads."""

import base64
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import tiktoken

TOKENIZER_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
TOKENIZER_HASH = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
DEFAULT_TOKENIZER_PATH = (
    Path(__file__).resolve().parents[3] / ".cache/tokenizers/cl100k_base.tiktoken"
)
# Pattern and special-token IDs match the installed tiktoken cl100k_base constructor.
PATTERN = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"


@lru_cache(maxsize=4)
def load_tokenizer(path: str = str(DEFAULT_TOKENIZER_PATH)) -> tiktoken.Encoding:
    """Construct cl100k_base locally, failing safely on missing or corrupted vocabulary assets."""
    try:
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != TOKENIZER_HASH:
            raise ValueError("Invalid vocabulary checksum")
        ranks = {
            base64.b64decode(token): int(rank)
            for token, rank in (line.split() for line in data.splitlines() if line)
        }
    except (OSError, ValueError):
        raise RuntimeError(
            "Tokenizer asset missing or invalid. Run scripts/prepare_tokenizer.py before preparing transcripts."
        ) from None
    return tiktoken.Encoding(
        name="cl100k_base",
        pat_str=PATTERN,
        mergeable_ranks=ranks,
        special_tokens={
            "<|endoftext|>": 100257,
            "<|fim_prefix|>": 100258,
            "<|fim_middle|>": 100259,
            "<|fim_suffix|>": 100260,
            "<|endofprompt|>": 100276,
        },
    )
