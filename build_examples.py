"""Build daily BTCUSDT examples with one shared prediction grid and target."""

import csv
import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from build_features import MEASUREMENTS, OUTPUT as FEATURES
from build_snapshots import OUTPUT as SNAPSHOTS
from check_quote_order import DAY, REPORT, SECOND
from split_days import split_days


OUTPUT = FEATURES.parent / "examples"
SECONDS = DAY // SECOND
HISTORY = 6
LABELS = ("UNCHANGED", "UP", "DOWN")


def read_day(day: date, partition: str, expected: dict):
    """Count consecutive fresh seconds ending at each grid point, resetting on breaks."""
    source = FEATURES / partition / f"{day}.csv"
    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * SECOND
    runs = np.zeros(SECONDS, dtype=np.int32)
    segments = np.zeros(SECONDS, dtype=np.int32)
    mid = np.empty(SECONDS, dtype=object)
    features = np.zeros((SECONDS, 3), dtype=np.float64)
    rows = 0
    with source.open(encoding="utf-8", newline="") as stream:
        for rows, row in enumerate(csv.DictReader(stream, strict=True), 1):
            i = rows - 1
            tick = start + i * SECOND
            if rows > SECONDS or int(row["time_us"]) != tick:
                raise ValueError(f"Unexpected grid time on {day} at row {rows}")
            if row["status"] != "available":
                if row["status"] not in ("no_quote", "stale", "invalid"):
                    raise ValueError(f"Unknown status at {tick}")
                continue

            segments[i] = int(row["segment"])
            if segments[i] <= 0 or not 0 <= tick - int(row["local_timestamp"]) <= SECOND:
                raise ValueError(f"Invalid segment or receipt time at {tick}")
            mid[i] = Decimal(row["mid_price"])
            if not mid[i].is_finite() or mid[i] <= 0:
                raise ValueError(f"Invalid midpoint at {tick}")
            features[i] = [row[field] for field in MEASUREMENTS[1:]]
            runs[i] = 1
            if i > 0 and segments[i] == segments[i - 1]:
                runs[i] += runs[i - 1]

    if rows != SECONDS or np.count_nonzero(runs) != expected["available"]:
        raise ValueError(f"Feature coverage mismatch on {day}")
    if not np.isfinite(features).all():
        raise ValueError(f"Nonfinite features on {day}")
    return start, runs, segments, mid, features


def build_day(day: date, partition: str, grid: dict, audit: dict) -> dict:
    """Index each example by t. Only the direction label can use the price at t + 1."""
    if grid["partition"] != partition or audit["partition"] != partition:
        raise ValueError(f"Partition mismatch on {day}")
    if grid["raw_rows"] != audit["rows"] or audit["reversals"]:
        raise ValueError(f"Check quote audit on {day}")
    start, runs, segments, mid, features = read_day(day, partition, grid)

    # A run of seven or more ending at t + 1 covers t - 5 through t + 1.
    t = np.flatnonzero(runs >= HISTORY + 1) - 1
    history = t[:, None] + np.arange(1 - HISTORY, 1)
    current = mid[t]
    future = mid[t + 1]
    # Decimal midpoints are exactly half the bid plus ask sum.
    label = np.select([future > current, future < current], [1, 2], default=0).astype(np.int8)

    # Subtract before converting to float. Only relative prices enter the history.
    relative = (mid[history] - current[:, None]).astype(np.float64)
    triples = features[history]
    sequence = np.concatenate((triples, relative[:, :, None]), axis=2)
    flat = np.column_stack((triples.reshape(t.size, HISTORY * 3), relative[:, :-1]))
    if not np.isfinite(relative).all():
        raise ValueError(f"Nonfinite relative prices on {day}")

    folder = OUTPUT / partition
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete_on_close=False) as temp:
        np.savez_compressed(
            temp, time_us=start + t * SECOND, segment=segments[t], label=label,
            snapshot=features[t], flat=flat, sequence=sequence,
        )
        temp.close()
        Path(temp.name).replace(folder / f"{day}.npz")

    # Count each excluded prediction time once, checking the outcome before history.
    pairs = int(np.count_nonzero(runs >= 2))
    counts = {name: int(np.count_nonzero(label == i)) for i, name in enumerate(LABELS)}
    return {
        "partition": partition,
        "raw_rows": audit["rows"],
        "rejected_rows": audit["rejected"],
        "receipt_gaps_over_1s": audit["receipt_gaps_over_1s"],
        "longest_receipt_gap_us": audit["longest_receipt_gap_us"],
        "excluded": {
            "missing_grid_point": SECONDS - grid["available"],
            "no_continuous_outcome": grid["available"] - pairs,
            "incomplete_history": pairs - t.size,
        },
        "eligible": t.size,
        "labels": counts,
        "absent_classes": [name for name, count in counts.items() if not count],
        "majority_over_half": [name for name, count in counts.items() if count * 2 > t.size],
    }


def main() -> None:
    grids = json.loads((SNAPSHOTS / "summary.json").read_text(encoding="utf-8"))
    audits = json.loads(REPORT.read_text(encoding="utf-8"))
    report = {}
    for partition, days in split_days().items():
        for day in days:
            key = day.isoformat()
            report[key] = build_day(day, partition, grids[key], audits[key])
            print(f"{day}  {partition}  {report[key]['eligible']:,} eligible", flush=True)
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
