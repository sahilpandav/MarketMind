"""Derive top-of-book measurements from each available one-second snapshot."""

import csv
import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile

from build_snapshots import OUTPUT as SNAPSHOTS
from check_quote_order import DAY, SECOND
from split_days import split_days


OUTPUT = SNAPSHOTS.parent / "features"
METADATA = ("time_us", "status", "segment", "local_timestamp")
MEASUREMENTS = ("mid_price", "spread", "displayed_quantity", "imbalance")
MISSING = ("",) * len(MEASUREMENTS)


def measurements(row: dict[str, str]) -> tuple[Decimal, ...]:
    """Keep the midpoint for labels and relative prices, separate from model inputs."""
    bid = Decimal(row["bid_price"])
    ask = Decimal(row["ask_price"])
    bid_qty = Decimal(row["bid_amount"])
    ask_qty = Decimal(row["ask_amount"])
    finite = all(value.is_finite() for value in (bid, ask, bid_qty, ask_qty))
    if not finite or not (0 < bid < ask and bid_qty > 0 and ask_qty > 0):
        raise ValueError(f"Invalid quote at {row['time_us']}")

    mid_price = (bid + ask) / 2
    spread = ask - bid
    displayed_quantity = bid_qty + ask_qty
    imbalance = (bid_qty - ask_qty) / displayed_quantity
    return mid_price, spread, displayed_quantity, imbalance


def build_day(day: date, partition: str, expected: dict) -> int:
    """Preserve the complete UTC grid, including missing seconds and segment IDs."""
    source = SNAPSHOTS / partition / f"{day}.csv"
    folder = OUTPUT / partition
    folder.mkdir(parents=True, exist_ok=True)
    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * SECOND
    rows = available = 0
    with source.open(encoding="utf-8", newline="") as snapshots, NamedTemporaryFile(
        "w", dir=folder, encoding="utf-8", newline="", delete_on_close=False
    ) as temp:
        writer = csv.writer(temp)
        writer.writerow((*METADATA, *MEASUREMENTS))
        for row in csv.DictReader(snapshots, strict=True):
            if int(row["time_us"]) != start + rows * SECOND:
                raise ValueError(f"Unexpected snapshot time on {day} at row {rows + 1}")
            metadata = [row[field] for field in METADATA]
            if row["status"] == "available":
                writer.writerow((*metadata, *measurements(row)))
                available += 1
            else:
                writer.writerow((*metadata, *MISSING))
            rows += 1

        if rows != DAY // SECOND or available != expected["available"]:
            raise ValueError(f"Snapshot count mismatch on {day}")
        temp.close()
        Path(temp.name).replace(folder / source.name)
    return available


def main() -> None:
    summary = json.loads((SNAPSHOTS / "summary.json").read_text(encoding="utf-8"))
    for partition, days in split_days().items():
        for day in days:
            available = build_day(day, partition, summary[day.isoformat()])
            print(f"{day}  {partition}  {available:,} available snapshots", flush=True)


if __name__ == "__main__":
    main()
