"""ESPN public scoreboard JSON -> the project's match table.

ESPN's site API is public but undocumented, so requests are kept small,
spaced out and cached as raw JSON in data/cache/espn/. The parser turns the
saved responses into the same columns as the Football-Data files
(Div, Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR) plus match statistics.
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import config

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
ESPN_SLUGS = {"E0": "eng.1", "SP1": "esp.1", "I1": "ita.1", "D1": "ger.1",
              "F1": "fra.1", "T1": "tur.1"}
CACHE_DIR = config.ROOT / "data" / "cache" / "espn"
# Team statistics copied into the match table when ESPN provides them.
STATS = {"totalShots": "S", "shotsOnTarget": "ST", "wonCorners": "C",
         "foulsCommitted": "F", "possessionPct": "POS"}


def month_ranges(start: date, end: date):
    """Yield (first_day, last_day) for every month between start and end."""
    current = start.replace(day=1)
    while current <= end:
        nxt = (current.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield current, min(nxt - timedelta(days=1), end)
        current = nxt


def fetch(start: date, end: date, leagues=None, cache_dir: Path = CACHE_DIR,
          pause: float = 2.0, refresh_after: date | None = None):
    """Download one scoreboard per league and month into cache_dir.

    Months that are already cached are skipped unless they end on or after
    `refresh_after` (used to refresh the running month).
    """
    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for div in leagues or config.LEAGUES:
        for first, last in month_ranges(start, end):
            path = cache_dir / f"{div}_{first:%Y%m}.json"
            if path.exists() and not (refresh_after and last >= refresh_after):
                report.append((path.name, "cached"))
                continue
            # ESPN rejects day ranges for soccer but accepts a whole month as YYYYMM.
            params = {"dates": f"{first:%Y%m}", "limit": 1000}
            try:
                response = requests.get(BASE.format(slug=ESPN_SLUGS[div]),
                                        params=params, timeout=30)
                response.raise_for_status()
                path.write_text(response.text, encoding="utf-8")
                report.append((path.name, f"{len(response.json().get('events', []))} events"))
            except (requests.RequestException, ValueError) as error:
                report.append((path.name, f"failed: {error}"))
            time.sleep(pause)
    return report


def season_code(day: pd.Timestamp) -> str:
    """European seasons start in July: 2024-08-10 -> '2425'."""
    start = day.year if day.month >= 7 else day.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def parse_event(event: dict, div: str) -> dict | None:
    competition = event["competitions"][0]
    status = competition.get("status", event.get("status", {})).get("type", {})
    completed = bool(status.get("completed"))
    sides = {c["homeAway"]: c for c in competition["competitors"]}
    if set(sides) != {"home", "away"}:
        return None
    home, away = sides["home"], sides["away"]
    # Fixtures that are not finished are kept with empty scores; the cleaning
    # step in data.py removes them and reports how many there were.
    hg = int(home["score"]) if completed else None
    ag = int(away["score"]) if completed else None
    day = pd.Timestamp(event["date"]).tz_convert("Europe/Istanbul").tz_localize(None).normalize()
    row = {"Div": div, "Date": day, "HomeTeam": home["team"]["displayName"],
           "AwayTeam": away["team"]["displayName"], "FTHG": hg, "FTAG": ag,
           "FTR": (None if not completed else "H" if hg > ag else "A" if ag > hg else "D"),
           "Season": season_code(day), "espn_id": event["id"]}
    for prefix, side in (("H", home), ("A", away)):
        values = {s.get("name"): s.get("displayValue") for s in side.get("statistics", [])}
        for name, short in STATS.items():
            value = values.get(name) if completed else None
            row[f"{prefix}{short}"] = pd.to_numeric(value, errors="coerce")
    return row


def parse_cache(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(cache_dir.glob("*_*.json")):
        div = path.stem.split("_")[0]
        for event in json.loads(path.read_text(encoding="utf-8")).get("events", []):
            row = parse_event(event, div)
            if row:
                rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.drop_duplicates("espn_id")
    frame["FTHG"] = frame["FTHG"].astype("Int64")
    frame["FTAG"] = frame["FTAG"].astype("Int64")
    frame["Date"] = frame["Date"].dt.strftime("%d/%m/%Y")
    return frame


def export_raw(frame: pd.DataFrame, raw_dir: Path = config.RAW_DIR):
    """Write one CSV per league and season, in the same layout as Football-Data."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for (div, season), part in frame.groupby(["Div", "Season"]):
        path = raw_dir / f"{div}_{season}.csv"
        part.drop(columns=["Season"]).to_csv(path, index=False)
        written.append((path.name, len(part)))
    return written
