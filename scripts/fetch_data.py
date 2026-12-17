"""Download the Football-Data.co.uk CSV files into data/raw/.

Usage:
    python scripts/fetch_data.py              # leagues and seasons from config.py
    python scripts/fetch_data.py --overwrite  # refresh files, e.g. the running season
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kickpredict import config  # noqa: E402
from kickpredict.data import download  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true",
                        help="download files again even if they exist")
    args = parser.parse_args()
    for name, status in download(overwrite=args.overwrite):
        print(f"{name:14} {status}")
    print(f"Files are in {config.RAW_DIR}")


if __name__ == "__main__":
    main()
