"""Inspect the 2024 Binance Spot quote archives without saving market data."""

import csv
import gzip
import io
import zlib
from datetime import UTC, date, datetime
from http.client import HTTPException
from urllib.request import Request, urlopen


BASE_URL = "https://datasets.tardis.dev/v1/binance/quotes"
SAMPLE_BYTES = 4096
REQUIRED = {
    "exchange", "symbol", "timestamp", "local_timestamp",
    "ask_amount", "ask_price", "bid_price", "bid_amount",
}


def quote_url(day: date) -> str:
    return f"{BASE_URL}/{day:%Y/%m/%d}/BTCUSDT.csv.gz"


def inspect_day(day: date) -> int | None:
    """Check the header and first quote, returning the compressed size if known."""
    request = Request(quote_url(day), headers={"Range": f"bytes=0-{SAMPLE_BYTES - 1}"})
    with urlopen(request, timeout=15) as response:
        if response.status == 206:
            # Content-Length here describes only the returned range.
            span, _, total = response.headers.get("Content-Range", "").partition("/")
            if not span.startswith("bytes 0-"):
                raise ValueError("expected a range starting at byte zero")
        elif response.status == 200:
            # Some servers ignore Range. Still read only the prefix.
            total = response.headers.get("Content-Length", "")
        else:
            raise ValueError(f"unexpected HTTP status {response.status}")
        prefix = response.read(SAMPLE_BYTES)

    with gzip.GzipFile(fileobj=io.BytesIO(prefix)) as stream:
        header = stream.readline(1024).decode("utf-8-sig")
        first = stream.readline(1024).decode("utf-8")
    if not header.endswith("\n") or not first.endswith("\n"):
        raise ValueError("incomplete header or first row")
    rows = csv.DictReader([header, first])
    missing = REQUIRED.difference(rows.fieldnames or [])
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    row = next(rows, None)
    if not row or row["exchange"] != "binance" or row["symbol"] != "BTCUSDT":
        raise ValueError("unexpected venue or instrument")
    seconds = int(row["local_timestamp"] or "") // 1_000_000
    if datetime.fromtimestamp(seconds, UTC).date() != day:
        raise ValueError("first receipt time falls outside the requested UTC day")
    return int(total) if total.isdecimal() else None


def main() -> int:
    sizes = []
    for month in range(1, 13):
        day = date(2024, month, 1)
        try:
            size = inspect_day(day)
        except (OSError, HTTPException, ValueError, OverflowError, EOFError, csv.Error, zlib.error) as error:
            print(f"{day}  Could not verify: {error}", flush=True)
            continue
        if size is None:
            print(f"{day}  Sample OK, compressed size unknown", flush=True)
        else:
            sizes.append(size)
            print(f"{day}  Sample OK, {size:,} bytes", flush=True)

    if len(sizes) != 12:
        print(f"Verified samples with known sizes: {len(sizes)}/12. Total unavailable.")
        return 1
    print(f"Total compressed size: {sum(sizes):,} bytes ({sum(sizes) / 2**20:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
