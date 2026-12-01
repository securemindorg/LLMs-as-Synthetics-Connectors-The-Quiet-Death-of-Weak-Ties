#!/usr/bin/env python3
"""
Download and verify empirical corporate communication datasets from SNAP
for the "LLMs as Synthetic Connectors" study (Proposal 02).

Datasets downloaded (all public academic datasets hosted by Stanford SNAP):
  1. email-Eu-core                 (directed static graph, 1,005 nodes, 25,571 edges)
  2. email-Eu-core-dept-labels     (ground-truth labels for 42 departments)
  3. email-Eu-core-temporal        (directed temporal graph, 332,334 events over 803 days)
  4. email-Enron                   (Enron email graph, 36,692 nodes, 183,831 edges)

Uses Python standard library only (Python 3.9+); no third-party dependencies required.

Usage:
  python download_data.py
  python download_data.py --out-dir data/raw --force
  python download_data.py --datasets eu_core eu_core_labels
  python download_data.py --no-extract
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple


DATASETS: Dict[str, Dict[str, str]] = {
    "eu_core": {
        "filename": "email-Eu-core.txt.gz",
        "url": "https://snap.stanford.edu/data/email-Eu-core.txt.gz",
        "description": "Directed static email network (European research institution, 1,005 nodes, 25,571 edges)",
        "citation": "Yin, Benson, Leskovec, & Gleich (KDD 2017); Leskovec, Kleinberg, & Faloutsos (TKDD 2007)",
    },
    "eu_core_labels": {
        "filename": "email-Eu-core-department-labels.txt.gz",
        "url": "https://snap.stanford.edu/data/email-Eu-core-department-labels.txt.gz",
        "description": "Ground-truth department memberships (42 departments) for email-Eu-core",
        "citation": "Yin, Benson, Leskovec, & Gleich (KDD 2017)",
    },
    "eu_core_temporal": {
        "filename": "email-Eu-core-temporal.txt.gz",
        "url": "https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz",
        "description": "Directed temporal email events (986 nodes, 332,334 temporal edges over 803 days)",
        "citation": "Paranjape, Benson, & Leskovec (WSDM 2017)",
    },
    "enron": {
        "filename": "email-Enron.txt.gz",
        "url": "https://snap.stanford.edu/data/email-Enron.txt.gz",
        "description": "Enron email communication graph (36,692 nodes, 183,831 edges)",
        "citation": "Leskovec, Lang, Dasgupta, & Mahoney (Internet Mathematics 2009); Klimt & Yang (CEAS 2004)",
    },
}

USER_AGENT = "SyntheticConnectorsResearchDownloader/1.0 (+https://snap.stanford.edu/data/)"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def format_bytes(num_bytes: int) -> str:
    """Return human-readable file size."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    """Stream-download a URL to dest atomically via a temporary .part file."""
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            downloaded = 0

            with tmp_dest.open("wb") as out:
                while True:
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        pct = (downloaded / total_bytes) * 100
                        print(
                            f"\r    Downloading {dest.name}: {pct:5.1f}% "
                            f"({format_bytes(downloaded)} / {format_bytes(total_bytes)})",
                            end="",
                            flush=True,
                        )
                    else:
                        print(
                            f"\r    Downloading {dest.name}: {format_bytes(downloaded)}",
                            end="",
                            flush=True,
                        )
            print()  # newline after progress
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise

    if tmp_dest.stat().st_size == 0:
        tmp_dest.unlink()
        raise RuntimeError(f"Downloaded file is empty: {url}")

    tmp_dest.replace(dest)


def verify_and_extract_gzip(gz_path: Path, extract: bool) -> Tuple[int, int, Path | None]:
    """
    Validate gzip integrity, count non-comment data lines and comment lines,
    and optionally write the decompressed .txt file alongside the .gz archive.
    """
    txt_path = gz_path.with_suffix("") if extract else None
    data_lines = 0
    comment_lines = 0

    with gzip.open(gz_path, "rb") as gz_in:
        if txt_path is not None:
            tmp_txt = txt_path.with_suffix(txt_path.suffix + ".part")
            try:
                with tmp_txt.open("wb") as txt_out:
                    shutil.copyfileobj(gz_in, txt_out)
                tmp_txt.replace(txt_path)
            except Exception:
                if tmp_txt.exists():
                    tmp_txt.unlink()
                raise

    # Count records cleanly from the gzip stream
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                comment_lines += 1
            else:
                data_lines += 1

    return data_lines, comment_lines, txt_path


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download SNAP empirical email networks for the Synthetic Connectors study."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw"),
        help="Output directory for downloaded files (default: data/raw)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS.keys()),
        default=list(DATASETS.keys()),
        help="Subset of datasets to download (default: all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Keep only .txt.gz archives without decompressing to .txt",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP request timeout in seconds (default: 60)",
    )
    return parser.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    extract = not args.no_extract

    manifest_path = out_dir / "manifest.json"
    manifest: Dict[str, object] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Stanford Network Analysis Project (SNAP)",
        "notes": [
            "Node IDs in email-Eu-core-temporal.txt do NOT map 1-to-1 to node IDs in email-Eu-core.txt.",
            "email-Enron.txt is an undirected graph containing both internal Enron and external addresses; "
            "filter/extract the core subgraph during ingestion (src/ingest.py).",
        ],
        "files": {},
    }

    print(f"Saving datasets to: {out_dir.resolve()}\n")
    failures = 0

    for key in args.datasets:
        meta = DATASETS[key]
        gz_path = out_dir / meta["filename"]
        print(f"[{key}] {meta['description']}")

        try:
            if gz_path.exists() and not args.force:
                print(f"    Exists locally ({format_bytes(gz_path.stat().st_size)}); skipping download (use --force to overwrite).")
            else:
                download_file(meta["url"], gz_path, timeout=args.timeout)

            data_lines, comment_lines, txt_path = verify_and_extract_gzip(gz_path, extract=extract)
            checksum = sha256_file(gz_path)

            print(
                f"    Verified OK | records: {data_lines:,} | header/comments: {comment_lines} | "
                f"gz size: {format_bytes(gz_path.stat().st_size)}"
            )
            if txt_path is not None:
                print(f"    Extracted  -> {txt_path} ({format_bytes(txt_path.stat().st_size)})")

            manifest["files"][key] = {
                "url": meta["url"],
                "gz_file": gz_path.name,
                "txt_file": txt_path.name if txt_path else None,
                "gz_bytes": gz_path.stat().st_size,
                "sha256_gz": checksum,
                "record_lines": data_lines,
                "comment_lines": comment_lines,
                "citation": meta["citation"],
            }
        except (urllib.error.URLError, TimeoutError, OSError, gzip.BadGzipFile, RuntimeError) as exc:
            failures += 1
            print(f"    ERROR: Failed to fetch/verify {key}: {exc}", file=sys.stderr)

        print()

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote reproducibility manifest -> {manifest_path}")

    if failures:
        print(f"\nCompleted with {failures} error(s).", file=sys.stderr)
        return 1

    print("\nAll requested datasets downloaded and verified successfully.")
    print("Note: Per SNAP documentation, node IDs in email-Eu-core-temporal do not match")
    print("the static email-Eu-core IDs—use email-Eu-core + department labels for cross-silo")
    print("brokerage, and email-Eu-core-temporal separately to calibrate tie-weight distributions.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
