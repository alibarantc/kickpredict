"""Download ESPN scoreboards and convert them to data/raw/<league>_<season>.csv.

Usage:
    python scripts/fetch_espn.py                 # fetch missing months, then convert
    python scripts/fetch_espn.py --convert-only  # only convert data/cache/espn/*.json
    python scripts/fetch_espn.py --cache-dir PATH --convert-only
"""
import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kickpredict import sources_espn  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convert-only", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=sources_espn.CACHE_DIR)
    parser.add_argument("--start", default="2022-07-01", help="first day (YYYY-MM-DD)")
    args = parser.parse_args()

    if not args.convert_only:
        today = date.today()
        report = sources_espn.fetch(date.fromisoformat(args.start), today,
                                    cache_dir=args.cache_dir,
                                    refresh_after=today.replace(day=1))
        for name, status in report:
            print(f"{name:16} {status}")

    frame = sources_espn.parse_cache(args.cache_dir)
    print(f"{len(frame):,} matches parsed ({frame['FTR'].notna().sum():,} completed)")
    for name, rows in sources_espn.export_raw(frame):
        print(f"{name:14} {rows:4} rows")


if __name__ == "__main__":
    main()
