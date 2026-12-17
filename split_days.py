"""Assign whole UTC quote days before building snapshots or prediction windows."""

import json
from datetime import date

from download_quotes import MANIFEST, RAW


def split_days() -> dict[str, tuple[date, ...]]:
    """Keep the pilot boundaries fixed even if an archive is missing."""
    days = tuple(date(2024, month, 1) for month in range(1, 13))
    return {
        "train": days[:8],
        "validation": days[8:10],
        "test": days[10:],
    }


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    partitions = split_days()
    for days in partitions.values():
        for day in days:
            if day.isoformat() not in manifest or not (RAW / f"{day}.csv.gz").is_file():
                print(f"Missing manifest entry or archive for {day} UTC")
                return 1

    for name, days in partitions.items():
        rows = sum(manifest[day.isoformat()]["rows"] for day in days)
        print(f"{name} ({len(days)} days, {rows:,} raw rows):", *days)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
