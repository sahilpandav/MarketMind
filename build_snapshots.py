"""Sample the latest available BTCUSDT quote at each whole UTC second."""

import csv
import json
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from check_quote_order import DAY, FIELDS, SECOND, check_day
from download_quotes import MANIFEST
from split_days import split_days


OUTPUT = Path(__file__).resolve().parent / "data" / "snapshots"


class SnapshotWriter:
    """Track one day in file order. Segment IDs are local to that day."""

    def __init__(self, destination, start: int):
        self.writer = csv.writer(destination)
        self.writer.writerow(("time_us", "status", "segment", "local_timestamp", *FIELDS))
        self.tick = start
        self.latest = None
        self.received = None
        self.segment = 0
        self.continuous = False
        self.counts = Counter()

    def on_quote(self, receipt: int, row: dict[str, str] | None) -> None:
        # Delay the exact receipt second until all quotes tied at that time arrive.
        self.write_before(receipt)
        self.received = receipt
        self.latest = row
        if row is None:
            self.continuous = False

    def write_before(self, limit: int) -> None:
        while self.tick < limit:
            if self.latest is None:
                status = "no_quote" if self.received is None else "invalid"
            elif self.tick - self.received > SECOND:
                status = "stale"
            else:
                status = "available"

            if status == "available":
                if not self.continuous:
                    self.segment += 1
                    self.continuous = True
                values = [self.latest[field] for field in FIELDS]
                self.writer.writerow((self.tick, status, self.segment, self.received, *values))
            else:
                self.continuous = False
                self.writer.writerow((self.tick, status, "", "", *([""] * len(FIELDS))))
            self.counts[status] += 1
            self.tick += SECOND


def build_day(day: date, partition: str, expected: dict) -> dict:
    """Publish the daily grid only after the entire source passes the audit."""
    folder = OUTPUT / partition
    folder.mkdir(parents=True, exist_ok=True)
    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * SECOND
    with NamedTemporaryFile(
        "w", dir=folder, encoding="utf-8", newline="", delete_on_close=False
    ) as temp:
        grid = SnapshotWriter(temp, start)
        audit = check_day(day, expected, on_quote=grid.on_quote)
        if audit["reversals"] or not audit["valid"]:
            raise ValueError(f"{day} requires investigation before sampling")
        grid.write_before(start + DAY)
        temp.close()
        Path(temp.name).replace(folder / f"{day}.csv")

    return {
        "partition": partition,
        "raw_rows": audit["rows"],
        "available": grid.counts["available"],
        "missing": grid.counts.total() - grid.counts["available"],
        "no_quote": grid.counts["no_quote"],
        "invalid": grid.counts["invalid"],
        "stale": grid.counts["stale"],
        "segments": grid.segment,
    }


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    report = {}
    for partition, days in split_days().items():
        for day in days:
            key = day.isoformat()
            report[key] = build_day(day, partition, manifest[key])
            print(day, report[key], flush=True)
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
