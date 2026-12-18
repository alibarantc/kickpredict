# ⚽ Predictive Football

**Can a team's last five league matches help predict its next result?**

Predictive Football (repository `kickpredict`) is a Programming for Data Science term project exploring that question across six European football leagues. The Streamlit app lets fans choose a fixture or two clubs, compare their recent form and see three estimated probabilities for the result.

| | |
| --- | --- |
| **Student** | Ali Baran Yılmaz · student number: _to be added_ |
| **Course** | Programming for Data Science, term project |
| **Live app** | _Streamlit Community Cloud link to be added after deployment_ |

[Data](#data-and-coverage) · [Features](#from-results-to-form) · [Evaluation](#evaluation) · [Run locally](#local-setup) · [References](#references)

## The prediction task

A user chooses one league, a home team and a different away team. The model estimates the result at full time. Each row in the source data represents one league fixture. The target column is `FTR`.

| Code | Outcome | Example score |
| --- | --- | --- |
| H | Home win | 2–1 |
| D | Draw | 1–1 |
| A | Away win | 0–2 |

For example, a supporter might select Galatasaray at home against Fenerbahçe. The app shows the form behind each estimate, the date of the latest data and the model's historical test accuracy. Reversing the teams changes which club supplies the home features.

The three probabilities sum to 100% before rounding. A leading outcome of 42% would still leave a combined 58% chance for the other two outcomes. Historical accuracy measures performance across many matches and cannot establish how reliable a single percentage is.

## Data and coverage

The data comes from ESPN's public soccer scoreboards ([espn.com/soccer/scoreboard](https://www.espn.com/soccer/scoreboard)), read through the JSON feed that the ESPN website itself uses (`site.api.espn.com/apis/site/v2/sports/soccer/<league>/scoreboard?dates=YYYYMM`). It covers five seasons, 2022/23 through the running 2026/27 season (until 14 December 2026), with **9,361 fixtures**, of which **9,287 are completed**.

The original plan was [Football-Data.co.uk](https://www.football-data.co.uk/data.php). That site could not be reached from the author's networks in Türkiye (blocked by the mobile operator and intercepted by a network firewall; checked on 17 and 18 December 2026), so the project switched to ESPN, which also adds match statistics. The code still reads files in the same column layout, so Football-Data CSVs can be dropped into `data/raw/` instead.

| Country | Competition | Code in this project | ESPN league |
| --- | --- | --- | --- |
| England | Premier League | E0 | eng.1 |
| Spain | La Liga | SP1 | esp.1 |
| Italy | Serie A | I1 | ita.1 |
| Germany | Bundesliga | D1 | ger.1 |
| France | Ligue 1 | F1 | fra.1 |
| Türkiye | Süper Lig | T1 | tur.1 |

The converted data is stored in the repository as one CSV per league and season (`data/raw/T1_2526.csv` and so on, under 1 MB in total), so the deployed app does not depend on ESPN being reachable. `scripts/fetch_espn.py` downloads the scoreboards again (2 seconds between requests, raw responses cached in `data/cache/`, which is not committed) and rebuilds the CSVs. ESPN's feed is undocumented and is used here for non-commercial, educational purposes only. Only factual match data (teams, scores and team statistics) is stored; there is no personal data.

### Fields used

| Column | Meaning | Role |
| --- | --- | --- |
| `Div` | Competition code | Separate each team's league history |
| `Date` | Date the match was played | Order fixtures and define the prediction cutoff |
| `HomeTeam`, `AwayTeam` | Clubs in the fixture | Look up each side's earlier matches |
| `FTHG`, `FTAG` | Full-time home and away goals | Update form after the result is known |
| `FTR` | Full-time result | Label for training and evaluation |
| `HST`, `AST` | Home and away shots on target | Shots-on-target form (missing for about 8% of matches) |
| `HS`, `AS`, `HC`, `AC`, `HF`, `AF`, `HPOS`, `APOS` | Shots, corners, fouls, possession | Kept for exploration |

## From results to form

For each club, collect its five most recent completed league matches before the fixture date. Count both home and away appearances. Always read the score from that club's perspective.

| Measure | Calculation over five matches |
| --- | --- |
| Goals scored per match | Goals scored by the club ÷ 5 |
| Goals conceded per match | Goals scored by opponents ÷ 5 |
| Points per match | (3 × wins + draws) ÷ 5 |
| Win rate | Wins ÷ 5 |
| Shots on target per match | Shots on target by the club ÷ matches with statistics (at least 3 of the 5) |

Computing these values separately for both clubs produces ten numeric predictors. The league code is added as one categorical predictor. Recent results are carried across seasons within the same league. If either team has fewer than five earlier results, the app explains that its form cannot be computed yet. Shots on target is missing when ESPN has no statistics for at least 3 of the 5 matches; such values are filled with the training median inside the model pipeline.

### Worked example

Suppose a club's previous scores were **2–1, 0–0, 1–2, 3–0 and 1–1**, with the club's goals shown first. The club scored seven goals, conceded four, won twice and drew twice.

| Goals scored per match | Goals conceded per match | Points per match | Win rate |
| --- | --- | --- | --- |
| 1.40 | 0.80 | 1.60 | 40% |

This example provides a small manual check for the feature calculation. Changing the score of the match being predicted must leave all of that match's inputs unchanged. Both checks are automated in `tests/test_features.py`.

## Streamlit sections

| Section | What the user can inspect |
| --- | --- |
| Data overview | Source, row counts, sample fixtures, column types and the frequency of H, D and A |
| Visual analysis | A histogram, a box plot by result and a scatter plot of home vs. away form (variables selectable), each with a written interpretation |
| Preparation | Date conversion, unplayed fixtures, duplicate checks, missing-value handling (dropping vs. median imputation), a correlation heatmap, form bands and one-hot encoding, each with before-and-after views, plus the scale check |
| Feature importance | Random Forest importance and chi-squared scores on the training seasons, as ranked tables and bar charts, plus a top-k comparison |
| Model evaluation | Chronological split, the pipeline, why Random Forest, accuracy, error rate, the home-win baseline and a confusion matrix |
| Match predictor | Upcoming fixture or team selectors (or a what-if form), three probabilities, a form radar chart and test performance |
| My team (extra) | Pick a favourite team in the sidebar (remembered in the page link): league position, last five results, cumulative points, the league table and a prediction for its next match |

## Evaluation

The **Random Forest** classifier can combine several conditions, such as a strong home attack facing an away defence that recently conceded few goals. Tree splits compare one variable with a threshold, so the model uses the original units without normalization. A fixed random seed (`random_state=42`) makes repeated runs identical. The scikit-learn `Pipeline` contains a median `SimpleImputer` for the numeric inputs, a `OneHotEncoder` for the league and a `RandomForestClassifier` (400 trees, `min_samples_leaf=20`).

1. Parse dates, check for duplicate fixtures and exclude incomplete results. Record the number of rows removed at each step.
2. Build each match's inputs before adding that match's score to either team's history.
3. Train on eligible matches from 2022/23 through 2024/25. Fit any learned preprocessing and compute feature importance on training data only.
4. Evaluate on 2025/26. The model stays fixed, while each test match uses the form known just before it was played.
5. Compare the model with always predicting a home win on the same fixtures. Inspect a confusion matrix to see how often the model recognises draws.

**Accuracy** is the share of correct predictions. **Error rate** is one minus accuracy. The results below come from running the code in this repository on the data in `data/raw/` (data up to 14 December 2026).

| Test measure | Result |
| --- | --- |
| Training fixtures (2022/23–2024/25) | 5,961 |
| Test fixtures (2025/26) | 2,017 |
| Always-home-win accuracy | 43.6% |
| Random Forest accuracy | 48.4% |
| Random Forest error rate | 51.6% |

The model predicts a draw for almost no matches, so most draws are counted as errors. Shots on target over the last five matches is the most important input for the forest.

### Interpretation and limitations

- Points per match and win rate are almost the same variable (r ≈ 0.97). The forest ranks points high and win rate low, so the ranking is read together with the correlation heatmap.
- Shots on target ranks above goals: creating chances is a steadier sign of quality than five results, which luck can swing.
- With strong home form (more than 2 points per match) the home side wins 60% of matches; with poor form (less than 1) only 35%. Form shifts the odds but never makes a result certain.
- Five matches can reflect an unusually strong or weak run of opponents. Injuries, transfers and starting lineups are not used.
- The prediction tab uses the latest form in the stored data (up to 14 December 2026). Run `scripts/fetch_espn.py` to refresh it.
- Probability calibration needs separate testing. The estimates are intended for exploring football data.

## Local setup

These Windows PowerShell commands install the packages and start the app. The data is already in `data/raw/`, so no download is needed.

```powershell
git clone https://github.com/alibarantc/kickpredict.git
cd kickpredict
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

In VS Code, open the cloned folder and select the Python interpreter inside `.venv`. Open the local URL printed by Streamlit.

To refresh the data with the latest matches and run the tests:

```powershell
.\.venv\Scripts\python.exe scripts\fetch_espn.py
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest tests
```

### Project structure

```
app.py                   Streamlit entry point (loads data, trains the cached model, lays out tabs)
kickpredict/config.py    Leagues, seasons, feature names, paths
kickpredict/data.py      Loading, cleaning and the last-5 form features
kickpredict/model.py     Chronological split, pipeline, evaluation, importance
kickpredict/charts.py    Plotly charts in one dark style
kickpredict/sources_espn.py  ESPN download and conversion
kickpredict/ui/          One module per tab
scripts/                 Data download scripts
tests/                   Checks for the form calculation and leakage
data/raw/                One CSV per league and season
```

## Deployment

The app is deployed on [Streamlit Community Cloud](https://share.streamlit.io): sign in with GitHub, choose `alibarantc/kickpredict`, branch `main` and `app.py`, then click **Deploy**. The theme comes from `.streamlit/config.toml` and the packages from `requirements.txt`. The data is read from `data/raw/`, so the deployed app needs no internet access to ESPN.

## Release checklist

- [x] Verify league coverage and compare a calculated form record with the worked example (`tests/test_features.py`).
- [x] Check that changing a future score cannot affect earlier predictions (`tests/test_features.py`).
- [x] Run the app and record the test results above.
- [ ] Add the course author details and complete the AI use statement.
- [ ] Deploy to Streamlit Community Cloud, add the public link and test it in a signed-out browser.

## References

- [ESPN • soccer scoreboards](https://www.espn.com/soccer/scoreboard) (data source, accessed 18 December 2026)
- [Football-Data • historical league results](https://www.football-data.co.uk/data.php) (originally planned source; same column layout, not reachable from the author's networks)
- [Football-Data • column definitions](https://www.football-data.co.uk/notes.txt)
- [pandas • rolling windows](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rolling.html)
- [scikit-learn • RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [scikit-learn • Pipeline, ColumnTransformer, SimpleImputer, OneHotEncoder, chi2](https://scikit-learn.org/stable/modules/compose.html)
- [Plotly • Python graphing library](https://plotly.com/python/)
- [Streamlit • documentation](https://docs.streamlit.io/)

## AI use statement

- **ChatGPT** helped interpret the assignment, explore project ideas, outline the evaluation and draft the first version of this README. It also generated and tested a separate exploratory prototype, whose results are not used here.
- **Claude (Anthropic, via Claude Code)** was used for the data-source research, for downloading and converting the ESPN data, and to write most of the application code in this repository (`app.py`, the `kickpredict/` package, `scripts/` and `tests/`) and the README updates, following the design decisions above (form features, chronological split, Random Forest, leakage-free pipeline).
- **How the output was checked:** the form calculation is tested against the worked example and a leakage test (`tests/test_features.py`); the app was run on the real data and every tab was opened without errors; the accuracy and error rate in the results table were produced by the code, not edited by hand. _The author will add here how they reviewed and understood each part of the code._
