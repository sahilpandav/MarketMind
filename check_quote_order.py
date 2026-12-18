"""Audit raw BTCUSDT quotes in file order, one UTC day at a time."""

import csv
import gzip
import hashlib
import json
import zlib
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from download_quotes import MANIFEST, RAW
from inspect_quotes import REQUIRED
from split_days import split_days


REPORT = Path(__file__).resolve().parent / "data" / "quote_quality.json"
SECOND = 1_000_000
DAY = 86_400 * SECOND
FIELDS = ("bid_price", "ask_price", "bid_amount", "ask_amount")


def rejection_reasons(row: dict[str, str]) -> list[str]:
    """Count each field problem separately, using decimal prices for comparisons."""
    reasons = []
    if row["exchange"] != "binance":
        reasons.append("invalid_exchange")
    if row["symbol"] != "BTCUSDT":
        reasons.append("invalid_symbol")
    # Both time fields in this 2024 dataset use Unix microseconds.
    stamp = row["timestamp"]
    if len(stamp) != 16 or not stamp.isdecimal() or stamp.startswith("0"):
        reasons.append("invalid_timestamp" if stamp else "missing_timestamp")

    values = {}
    for field in FIELDS:
        raw = row[field]
        if not raw:
            reasons.append(f"missing_{field}")
            continue
        try:
            value = Decimal(raw)
        except InvalidOperation:
            reasons.append(f"invalid_{field}")
            continue
        if not value.is_finite():
            reasons.append(f"invalid_{field}")
        elif value <= 0:
            reasons.append(f"nonpositive_{field}")
        else:
            values[field] = value
    if "bid_price" in values and "ask_price" in values:
        if values["bid_price"] >= values["ask_price"]:
            reasons.append("bid_at_or_above_ask")
    return reasons


def check_day(
    day: date,
    expected: dict,
    on_quote: Callable[[int, dict[str, str] | None], None] | None = None,
) -> dict:
    """Audit one archive and optionally forward unique quotes, using None for breaks."""
    path = RAW / f"{day}.csv.gz"
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected["sha256"]:
            raise ValueError("SHA-256 differs from the saved manifest")

    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * SECOND
    previous = None
    seen = set()
    reasons = Counter()
    rows = ties = reversals = duplicates = rejected = segments = 0
    gaps = longest = 0
    first_reversal = None
    in_segment = False
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as source:
        records = csv.reader(source, strict=True)
        header = next(records, [])
        if not REQUIRED.issubset(header) or len(header) != len(set(header)):
            raise ValueError("missing or duplicate columns")
        for rows, fields in enumerate(records, 1):
            row = dict(zip(header, fields, strict=True))
            receipt = row["local_timestamp"]
            if not receipt.isdecimal() or not start <= int(receipt) < start + DAY:
                raise ValueError(f"invalid UTC receipt time at data row {rows}")
            current = int(receipt)
            if previous is not None:
                diff = current - previous
                if diff == 0:
                    ties += 1
                elif diff < 0:
                    reversals += 1
                    if reversals == 1:
                        first_reversal = rows
                if diff > SECOND:
                    gaps += 1
                longest = max(longest, diff)
            # In ordered data, identical records can only occur within one receipt time.
            if current != previous:
                seen.clear()
            previous = current
            key = tuple(fields)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)

            problems = rejection_reasons(row)
            if on_quote is not None:
                on_quote(current, None if problems else row)
            if problems:
                rejected += 1
                reasons.update(problems)
                in_segment = False
            elif not in_segment:
                segments += 1
                in_segment = True

    if not rows or rows != expected["rows"]:
        raise ValueError("unexpected raw row count")
    return {
        "rows": rows, "ties": ties, "reversals": reversals,
        "first_reversal_row": first_reversal, "duplicates": duplicates,
        "rejected": rejected, "reasons": dict(reasons),
        "valid": rows - duplicates - rejected, "valid_runs": segments,
        "receipt_gaps_over_1s": gaps, "longest_receipt_gap_us": longest,
    }


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    report = {}
    failed = False
    for partition, days in split_days().items():
        for day in days:
            key = day.isoformat()
            try:
                stats = check_day(day, manifest[key])
            except (OSError, EOFError, ValueError, KeyError, csv.Error, zlib.error) as error:
                report[key] = {"partition": partition, "error": str(error)}
                print(f"{day}  Audit failed: {error}", flush=True)
                failed = True
                continue
            report[key] = {"partition": partition, **stats}
            if stats["reversals"] or not stats["valid"]:
                failed = True
            print(f"{day}  {partition}  {stats}", flush=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
