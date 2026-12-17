"""Checks for the form calculation. Run: python -m pytest tests"""
import pandas as pd

from kickpredict.data import add_form_features, clean, latest_form


def fixture_frame(rows):
    raw = pd.DataFrame(rows, columns=["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    raw["Season"] = "2425"
    matches, _ = clean(raw)
    return matches


# README worked example: club scores 2-1, 0-0, 1-2, 3-0, 1-1 (club goals first).
WORKED = [
    ["T1", "01/08/2024", "Club", "B", 2, 1, "H"],
    ["T1", "08/08/2024", "C", "Club", 0, 0, "D"],
    ["T1", "15/08/2024", "Club", "D", 1, 2, "A"],
    ["T1", "22/08/2024", "E", "Club", 0, 3, "A"],
    ["T1", "29/08/2024", "Club", "F", 1, 1, "D"],
    ["T1", "05/09/2024", "Club", "G", 4, 0, "H"],
]


def test_worked_example():
    featured = add_form_features(fixture_frame(WORKED))
    last = featured.iloc[-1]
    assert round(last["home_gs"], 2) == 1.40
    assert round(last["home_gc"], 2) == 0.80
    assert round(last["home_ppm"], 2) == 1.60
    assert round(last["home_win"], 2) == 0.40


def test_own_result_does_not_leak():
    changed = [r[:] for r in WORKED]
    changed[-1][4:7] = [0, 5, "A"]
    a = add_form_features(fixture_frame(WORKED)).iloc[-1]
    b = add_form_features(fixture_frame(changed)).iloc[-1]
    assert a["home_gs"] == b["home_gs"] and a["home_ppm"] == b["home_ppm"]


def test_fewer_than_five_matches_is_missing():
    featured = add_form_features(fixture_frame(WORKED))
    assert featured["home_gs"].iloc[:5].isna().all()


def test_latest_form_uses_last_five():
    form, used = latest_form(fixture_frame(WORKED), "T1", "Club")
    assert len(used) == 5
    assert round(form["gs"], 2) == round((0 + 1 + 3 + 1 + 4) / 5, 2)
