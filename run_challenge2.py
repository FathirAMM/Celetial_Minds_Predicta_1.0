"""Challenge 2: predict condition_text for the days where it is missing.

    python run_challenge2.py --data-dir path/to/data
"""
import argparse
from pathlib import Path

import pandas as pd

from predicta.classify import fill_missing_conditions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".", help="folder with daily_data.csv")
    parser.add_argument("--out", default="submission_challenge2.csv")
    parser.add_argument("--n-iter", type=int, default=50, help="random search rounds (lower is faster)")
    args = parser.parse_args()

    data = pd.read_csv(Path(args.data_dir) / "daily_data.csv")
    submission, holdout = fill_missing_conditions(data, n_iter=args.n_iter)
    submission.to_csv(args.out, index=False)
    print(f"Hold-out accuracy on known days: {holdout:.1%}")
    print(f"Saved {len(submission)} rows to {args.out}")


if __name__ == "__main__":
    main()
