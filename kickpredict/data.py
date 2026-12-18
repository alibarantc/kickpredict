"""Download, clean and combine the Football-Data.co.uk league files."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

KEEP_COLUMNS = ["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HST", "AST"]


def download(leagues=None, seasons=None, raw_dir: Path = config.RAW_DIR, overwrite=False):
    """Download one CSV per league and season into data/raw/.

    Returns a list of (file name, status) tuples. A season that has not started
    yet simply returns 404 and is reported, not raised.
    """
    import requests

    raw_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for season in seasons or config.SEASONS:
        for league in leagues or config.LEAGUES:
            path = raw_dir / f"{league}_{season}.csv"
            if path.exists() and not overwrite:
                report.append((path.name, "cached"))
                continue
            url = config.SOURCE_URL.format(season=season, league=league)
            try:
                response = requests.get(url, timeout=30)
                response.raise_for_status()
            except requests.RequestException as error:
                report.append((path.name, f"failed: {error}"))
                continue
            path.write_bytes(response.content)
            report.append((path.name, "downloaded"))
    return report


def read_raw_file(path: Path) -> pd.DataFrame:
    """Read one Football-Data file. Older files are latin-1 and some rows are blank."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    frame = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    frame = frame.loc[:, [c for c in KEEP_COLUMNS if c in frame.columns]]
    frame["Season"] = path.stem.split("_")[-1]
    return frame


def load_raw(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame:
    """Concatenate every data/raw/<league>_<season>.csv file that exists."""
    files = sorted(raw_dir.glob("*_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files in {raw_dir}. Run `python scripts/fetch_data.py` first."
        )
    return pd.concat([read_raw_file(f) for f in files], ignore_index=True)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Parse dates, drop blank/duplicate/incomplete rows and log every step."""
    log = []
    df = raw.copy()

    def step(name, before, after, why):
        log.append({"step": name, "rows before": before, "rows after": after,
                    "removed": before - after, "why": why})

    n = len(df)
    df = df.dropna(how="all", subset=["Date", "HomeTeam", "AwayTeam"])
    step("Blank lines", n, len(df), "Empty trailing lines in the source files")

    n = len(df)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])
    step("Unreadable dates", n, len(df), "Date could not be parsed as dd/mm/yyyy")

    n = len(df)
    df = df.drop_duplicates(subset=["Div", "Date", "HomeTeam", "AwayTeam"])
    step("Duplicate fixtures", n, len(df), "Same league, date and teams listed twice")

    n = len(df)
    df = df.dropna(subset=["FTHG", "FTAG", "FTR"])
    df = df[df["FTR"].isin(config.CLASS_ORDER)]
    step("Incomplete results", n, len(df), "Match not played yet or result missing")

    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    df["HomeTeam"] = df["HomeTeam"].str.strip()
    df["AwayTeam"] = df["AwayTeam"].str.strip()
    df = df.sort_values(["Date", "Div", "HomeTeam"]).reset_index(drop=True)
    df["match_id"] = df.index
    return df, log


def team_view(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match, with the score read from that team's side."""
    cols = ["match_id", "Div", "Date"]
    hst = matches["HST"] if "HST" in matches else np.nan
    ast = matches["AST"] if "AST" in matches else np.nan
    home = matches[cols].assign(
        team=matches["HomeTeam"], gs=matches["FTHG"], gc=matches["FTAG"], sot=hst)
    away = matches[cols].assign(
        team=matches["AwayTeam"], gs=matches["FTAG"], gc=matches["FTHG"], sot=ast)
    long = pd.concat([home, away], ignore_index=True)
    long["win"] = (long["gs"] > long["gc"]).astype(float)
    long["ppm"] = 3 * long["win"] + (long["gs"] == long["gc"]).astype(float)
    return long.sort_values(["Div", "team", "Date", "match_id"]).reset_index(drop=True)


def add_form_features(matches: pd.DataFrame, window: int = config.WINDOW) -> pd.DataFrame:
    """Attach each team's form over its previous `window` league matches.

    shift(1) makes sure the match being predicted never contributes to its own
    inputs: only results that were known before kick-off are used. History is
    carried across seasons within the same league.
    """
    long = team_view(matches)
    grouped = long.groupby(["Div", "team"], sort=False)
    for stat in config.FORM_STATS:
        # Results are always known: require the full window. Match statistics can
        # be missing, so shots on target only needs 3 of the last 5 matches.
        needed = window if stat in config.RESULT_STATS else 3
        long[f"form_{stat}"] = grouped[stat].transform(
            lambda s, n=needed: s.shift(1).rolling(window, min_periods=n).mean())
    form = long[["match_id", "team"] + [f"form_{s}" for s in config.FORM_STATS]]

    out = matches.copy()
    for side, team_col in (("home", "HomeTeam"), ("away", "AwayTeam")):
        renamed = form.rename(columns={"team": team_col, **{
            f"form_{s}": f"{side}_{s}" for s in config.FORM_STATS}})
        out = out.merge(renamed, on=["match_id", team_col], how="left")
    return out


def latest_form(matches: pd.DataFrame, league: str, team: str,
                window: int = config.WINDOW) -> tuple[dict | None, pd.DataFrame]:
    """Form of a team over its last `window` completed matches in a league.

    Returns (feature dict or None if fewer than `window` matches, the matches used).
    """
    long = team_view(matches[matches["Div"] == league])
    recent = long[long["team"] == team].tail(window)
    if len(recent) < window:
        return None, recent
    form = {stat: recent[stat].mean() for stat in config.FORM_STATS}
    if recent["sot"].notna().sum() < 3:
        form["sot"] = np.nan  # imputed by the model pipeline, as in training
    return form, recent


def build_dataset(raw_dir: Path = config.RAW_DIR):
    """Full pipeline used by the app: raw files -> cleaned matches with features."""
    raw = load_raw(raw_dir)
    matches, log = clean(raw)
    featured = add_form_features(matches)
    return raw, matches, featured, log
