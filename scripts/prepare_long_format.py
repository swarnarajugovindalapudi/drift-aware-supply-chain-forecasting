#!/usr/bin/env python
"""Convert time,node,target CSV into the project's canonical wide demand matrix."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drift_supply.data import pivot_long_format


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", default="data/processed/demand_matrix.csv")
    parser.add_argument("--date-col", required=True)
    parser.add_argument("--node-col", required=True)
    parser.add_argument("--target-col", required=True)
    parser.add_argument("--missing-policy", choices=["error", "zero", "time_interpolate"], default="error")
    args = parser.parse_args()
    pivot_long_format(args.input, args.output, args.date_col, args.node_col, args.target_col, args.missing_policy)

if __name__ == "__main__":
    main()
