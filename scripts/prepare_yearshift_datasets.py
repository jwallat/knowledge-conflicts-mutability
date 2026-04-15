"""
Prepare year-shifted dataset variants for the year-shift experiment.

Reads mutable_final.csv, filters rows whose Context contains "2025",
samples 1000 rows, then writes:
  - yearshift/mutable_0.csv  (base 2025 sample)
  - yearshift/mutable_1.csv  (context year shifted to 2026)
  - yearshift/mutable_5.csv  (context year shifted to 2030)
  - yearshift/mutable_10.csv (context year shifted to 2035)

All files are written relative to the project root unless --output-dir is given.
"""

import argparse
import os

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="Prepare year-shifted datasets.")
    parser.add_argument(
        "--source",
        default=os.path.join(BASE_DIR, "data", "recent_changes", "mutable_final.csv"),
        help="Path to mutable_final.csv",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_DIR, "data", "recent_changes", "yearshift"),
        help="Directory to write output CSVs",
    )
    parser.add_argument("--n", type=int, default=1000, help="Number of rows to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.source)
    df_2025 = df[df["Context"].str.contains("2025", na=False)]
    print(f"Rows with '2025' in Context: {len(df_2025)}")

    sampled = df_2025.sample(n=args.n, random_state=args.seed)

    shifts = {
        0: ("2025", "2025"),
        1: ("2025", "2026"),
        5: ("2025", "2030"),
        10: ("2025", "2035"),
    }

    for years, (src_year, dst_year) in shifts.items():
        shifted = sampled.copy()
        if src_year != dst_year:
            shifted["Context"] = shifted["Context"].str.replace(src_year, dst_year)
        out_path = os.path.join(args.output_dir, f"mutable_{years}.csv")
        shifted.to_csv(out_path, index=False)
        print(f"Wrote {len(shifted)} rows → {out_path}")


if __name__ == "__main__":
    main()
