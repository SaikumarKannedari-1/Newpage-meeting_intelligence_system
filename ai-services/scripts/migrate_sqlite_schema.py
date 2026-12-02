"""Explicitly migrate a stopped API's recognized legacy SQLite database without discarding data."""

import argparse
import json
from pathlib import Path

from ai_services.storage.migrate_sqlite import migrate_database


def main() -> None:
    """Convert only the named SQLite file and report counts and the recoverable backup path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", type=Path, required=True, help="Path to the stopped service's SQLite database"
    )
    arguments = parser.parse_args()
    print(json.dumps(migrate_database(arguments.database), indent=2))


if __name__ == "__main__":
    main()
