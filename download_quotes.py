"""Download and verify the twelve daily BTCUSDT quote archives for the pilot."""

import csv
import gzip
import hashlib
import json
import shutil
import zlib
from datetime import UTC, date, datetime
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from inspect_quotes import REQUIRED, quote_url


RAW = Path(__file__).resolve().parent / "data" / "raw" / "binance" / "quotes" / "BTCUSDT"
MANIFEST = RAW / "manifest.json"


def verify_archive(path: Path, day: date) -> dict:
    """Read through the gzip trailer and check the identity of every record."""
    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * 1_000_000
    end = start + 86_400_000_000
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as source:
        records = csv.reader(source, strict=True)
        header = next(records, [])
        missing = REQUIRED.difference(header)
        if missing or len(set(header)) != len(header):
            raise ValueError(f"invalid header, missing columns: {sorted(missing)}")
        venue, symbol, receipt = map(header.index, ("exchange", "symbol", "local_timestamp"))
        count = 0
        for count, row in enumerate(records, 1):
            if len(row) != len(header) or row[venue] != "binance" or row[symbol] != "BTCUSDT":
                raise ValueError(f"invalid record or instrument at row {count}")
            if not start <= int(row[receipt]) < end:
                raise ValueError(f"receipt time outside {day} UTC at row {count}")
        if not count:
            raise ValueError("archive contains no quotes")

    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"source": quote_url(day), "bytes": path.stat().st_size, "rows": count, "sha256": digest}


def acquire(day: date, previous: dict | None) -> dict:
    """Keep existing files and publish a new file only after verification."""
    target = RAW / f"{day}.csv.gz"
    if target.exists():
        info = verify_archive(target, day)
    else:
        with NamedTemporaryFile(dir=RAW, suffix=".part", delete_on_close=False) as temp:
            with urlopen(quote_url(day), timeout=60) as response:
                if response.status != 200:
                    raise ValueError(f"expected a full archive, got HTTP {response.status}")
                length = response.headers.get("Content-Length")
                shutil.copyfileobj(response, temp, length=256 * 1024)
                if length is not None and temp.tell() != int(length):
                    raise ValueError("download size differs from Content-Length")
            temp.close()
            info = verify_archive(Path(temp.name), day)
            if previous is not None and info != previous:
                raise ValueError("download differs from the saved manifest")
            target.hardlink_to(temp.name)

    if previous is not None and info != previous:
        raise ValueError("existing archive differs from the saved manifest")
    return info


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    total_bytes = total_rows = verified = 0
    for month in range(1, 13):
        day = date(2024, month, 1)
        key = day.isoformat()
        try:
            info = acquire(day, manifest.get(key))
        except (OSError, HTTPException, ValueError, EOFError, csv.Error, zlib.error) as error:
            print(f"{day}  Failed: {error}", flush=True)
            continue
        if key not in manifest:
            manifest[key] = info
            with NamedTemporaryFile("w", encoding="utf-8", dir=RAW, delete=False) as temp:
                json.dump(manifest, temp, indent=2, sort_keys=True)
                temp.write("\n")
            Path(temp.name).replace(MANIFEST)
        verified += 1
        total_bytes += info["bytes"]
        total_rows += info["rows"]
        print(f"{day}  Verified {info['rows']:,} rows, {info['bytes']:,} bytes", flush=True)

    print(f"Verified {verified}/12 archives, {total_rows:,} rows, {total_bytes:,} bytes")
    return int(verified != 12)


if __name__ == "__main__":
    raise SystemExit(main())
