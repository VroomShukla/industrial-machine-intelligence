"""Read-only CSV ingestion. The raw file is only read, never written."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path


class IngestionError(Exception):
    """Raised when the CSV file cannot be read as delimited UTF-8 text."""


@dataclass(frozen=True)
class RawRecord:
    """One physical CSV data record. Line numbers include the header line (line 1)."""

    line_number: int
    fields: tuple[str, ...]


@dataclass(frozen=True)
class RawDataset:
    """Raw file bytes metadata plus all rows exactly as stored in the CSV."""

    path: Path
    sha256: str
    size_bytes: int
    header: tuple[str, ...]
    records: tuple[RawRecord, ...]
    bom_present: bool = False


def ingest_csv(path: str | Path) -> RawDataset:
    """Read a CSV without modifying it and keep every record, including malformed ones."""
    path = Path(path)
    if not path.exists():
        raise IngestionError(f"Input file does not exist: {path}")
    if not path.is_file():
        raise IngestionError(f"Input path is not a file: {path}")
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise IngestionError(f"Could not read input file {path}: {exc}") from exc

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    bom_present = raw_bytes.startswith(b"\xef\xbb\xbf")
    try:
        text = raw_bytes.decode("utf-8-sig" if bom_present else "utf-8")
    except UnicodeDecodeError as exc:
        raise IngestionError(f"Input file is not valid UTF-8: {exc}") from exc

    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header_row = next(reader)
    except StopIteration as exc:
        raise IngestionError("Input file is empty; expected a header row.") from exc
    except csv.Error as exc:
        raise IngestionError(f"CSV parsing failed while reading the header: {exc}") from exc

    header = tuple(header_row)
    records: list[RawRecord] = []
    try:
        for fields in reader:
            records.append(RawRecord(line_number=reader.line_num, fields=tuple(fields)))
    except csv.Error as exc:
        raise IngestionError(f"CSV parsing failed at line {reader.line_num}: {exc}") from exc

    return RawDataset(
        path=path,
        sha256=sha256,
        size_bytes=len(raw_bytes),
        header=header,
        records=tuple(records),
        bom_present=bom_present,
    )
