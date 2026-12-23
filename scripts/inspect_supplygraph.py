#!/usr/bin/env python
"""Inspect tabular files in a local SupplyGraph checkout without modifying them."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

SUPPORTED = {".csv", ".tsv", ".parquet"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="Path to cloned SupplyGraph repository or extracted dataset folder")
    parser.add_argument("--max-files", type=int, default=30)
    args = parser.parse_args()
    root = Path(args.root)
    if not root.exists():
        raise SystemExit(f"Path does not exist: {root}")
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED]
    if not files:
        print("No CSV/TSV/Parquet files found. Check the repository's Code and Raw Dataset folders manually.")
        return
    print(f"Found {len(files)} tabular file(s) under {root.resolve()}")
    for path in files[:args.max_files]:
        print("\n" + "=" * 90)
        print(path.relative_to(root))
        try:
            if path.suffix.lower() == ".parquet":
                frame = pd.read_parquet(path)
            elif path.suffix.lower() == ".tsv":
                frame = pd.read_csv(path, sep="\t", nrows=5)
            else:
                frame = pd.read_csv(path, nrows=5)
            print("Columns:", list(frame.columns))
            print(frame.head(3).to_string(index=False))
        except Exception as exc:
            print(f"Could not preview file ({type(exc).__name__}): {exc}")
    if len(files) > args.max_files:
        print(f"\nOnly first {args.max_files} files shown. Increase --max-files to inspect more.")
    print("\nNext: identify the file(s) that contain time, node/product ID, demand target, and edge endpoints.")


if __name__ == "__main__":
    main()
