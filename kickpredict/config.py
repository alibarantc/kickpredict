"""Project-wide settings: leagues, seasons, feature names and file paths.

Change LEAGUES or SEASONS here to extend the project; every other module reads
from this file.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path(os.environ.get("KICKPREDICT_RAW_DIR", ROOT / "data" / "raw"))

SOURCE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
SOURCE_PAGE = "https://www.football-data.co.uk/data.php"
NOTES_PAGE = "https://www.football-data.co.uk/notes.txt"

LEAGUES = {
    "E0": "Premier League (England)",
    "SP1": "La Liga (Spain)",
    "I1": "Serie A (Italy)",
    "D1": "Bundesliga (Germany)",
    "F1": "Ligue 1 (France)",
    "T1": "Süper Lig (Türkiye)",
}

# Football-Data season codes: "2223" = 2022/23.
TRAIN_SEASONS = ["2223", "2324", "2425"]
TEST_SEASONS = ["2526"]
# Seasons used only to build up-to-date form for the prediction tab.
LIVE_SEASONS = ["2627"]
SEASONS = TRAIN_SEASONS + TEST_SEASONS + LIVE_SEASONS

WINDOW = 5  # number of earlier league matches that define "form"

FORM_STATS = {
    "gs": "goals scored per match",
    "gc": "goals conceded per match",
    "ppm": "points per match",
    "win": "win rate",
}
NUMERIC_FEATURES = [f"{side}_{stat}" for side in ("home", "away") for stat in FORM_STATS]
CATEGORICAL_FEATURES = ["Div"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "FTR"
CLASS_NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}
CLASS_ORDER = ["H", "D", "A"]

RANDOM_STATE = 42


def season_label(code: str) -> str:
    """'2425' -> '2024/25'."""
    return f"20{code[:2]}/{code[2:]}"
