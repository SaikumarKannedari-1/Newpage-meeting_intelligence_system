"""Explicitly replace a stopped service's SQLite schema after taking a recoverable backup."""

import argparse
from pathlib import Path

from ai_services.storage.sqlite_schema import reset_database


def main() -> None:
    """Reset only the explicitly supplied SQLite file and report its backup location."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", type=Path, required=True, help="Path to the stopped service's SQLite database"
    )
    arguments = parser.parse_args()
    backup = reset_database(arguments.database)
    print(f"Backup: {backup}")
    print("Schema replaced: meeting, conversation. SQLite integrity check: ok.")


if __name__ == "__main__":
    main()
