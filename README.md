# ⚽ Kick Predict

**Can a team's last five league matches help predict its next result?**

Kick Predict is a Programming for Data Science term project exploring that question across six European football leagues. The planned Streamlit app will let fans choose two clubs, compare their recent form and see three estimated probabilities for a fixture.

> **Project status • Planning**  
> This README describes the intended experiment. The application, evaluation results and public demo are pending.

[Data](#data-and-coverage) · [Features](#from-results-to-form) · [Evaluation](#evaluation) · [Run locally](#local-setup) · [References](#references)

## The prediction task

A user chooses one league, a home team and a different away team. The model estimates the result at full time. Each row in the source data represents one league fixture. The target column is `FTR`.

| Code | Outcome | Example score |
| --- | --- | --- |
| H | Home win | 2–1 |
| D | Draw | 1–1 |
| A | Away win | 0–2 |

For example, a supporter might select Galatasaray at home against Fenerbahçe. The interface should show the form behind each estimate, the date of the latest data and the model's historical test accuracy. Reversing the teams changes which club supplies the home features.

The three probabilities should sum to 100% before rounding. A leading outcome of 42% would still leave a combined 58% chance for the other two outcomes. Historical accuracy measures performance across many matches and cannot establish how reliable a single percentage is.

## Data and coverage

The proposed source is [Football-Data.co.uk](https://www.football-data.co.uk/data.php). The initial scope covers four seasons from 2022/23 through 2025/26, with one CSV per league and season.

| Country | Competition | File code |
| --- | --- | --- |
| England | Premier League | E0 |
| Spain | La Liga | SP1 |
| Italy | Serie A | I1 |
| Germany | Bundesliga | D1 |
| France | Ligue 1 | F1 |
| Türkiye | Süper Lig | T1 |

[Example CSV for the 2024/25 Süper Lig](https://www.football-data.co.uk/mmz4281/2425/T1.csv)

The planned loader will retrieve the files directly from the provider for league match prediction. Source files will stay outside version control. The app should report missing files and the most recent completed match date so users can see the coverage of each league.

### Fields used

| Column | Meaning | Role |
| --- | --- | --- |
| `Div` | Competition code | Separate each team's league history |
| `Date` | Date the match was played | Order fixtures and define the prediction cutoff |
| `HomeTeam`, `AwayTeam` | Clubs in the fixture | Look up each side's earlier matches |
| `FTHG`, `FTAG` | Full-time home and away goals | Update form after the result is known |
| `FTR` | Full-time result | Label for training and evaluation |

## From results to form

For each club, collect its five most recent completed league matches before the fixture date. Count both home and away appearances. Always read the score from that club's perspective.

| Measure | Calculation over five matches |
| --- | --- |
| Goals scored per match | Goals scored by the club ÷ 5 |
| Goals conceded per match | Goals scored by opponents ÷ 5 |
| Points per match | (3 × wins + draws) ÷ 5 |
| Win rate | Wins ÷ 5 |

Computing these values separately for both clubs produces eight numeric predictors. The initial design carries recent results across seasons within the same league. If either team has fewer than five earlier results, the app should explain why the fixture is unavailable.

### Worked example

Suppose a club's previous scores were **2–1, 0–0, 1–2, 3–0 and 1–1**, with the club's goals shown first. The club scored seven goals, conceded four, won twice and drew twice.

| Goals scored per match | Goals conceded per match | Points per match | Win rate |
| --- | --- | --- | --- |
| 1.40 | 0.80 | 1.60 | 40% |

This example provides a small manual check for the feature calculation. Changing the score of the match being predicted must leave all eight inputs for that match unchanged.

## Planned Streamlit sections

| Section | What the user can inspect |
| --- | --- |
| Data overview | Source, row counts, sample fixtures, column types and the frequency of H, D and A |
| Visual analysis | A histogram of recent scoring rates and a box plot of points per match by outcome, each with a written interpretation |
| Preparation | Date conversion, missing results, duplicate checks, before-and-after examples and a correlation heatmap |
| Feature importance | A ranked table and bar chart showing the contribution of each input to the fitted forest |
| Model evaluation | Training and test periods, sample sizes, accuracy, error rate and a simple baseline |
| Match predictor | League and team selectors, side-by-side form, three probabilities and test performance |

## Evaluation

The proposed **Random Forest** classifier can combine several conditions, such as a strong home attack facing an away defence that recently conceded few goals. Tree splits compare one variable with a threshold, so the initial model will use the original units. A fixed random seed will make repeated runs easier to compare.

1. Parse dates, check for duplicate fixtures and exclude incomplete results. Record the number of rows removed at each step.
2. Build each match's inputs before adding that match's score to either team's history.
3. Train on eligible matches from 2022/23 through 2024/25. Fit any learned preprocessing and compute feature importance on training data only.
4. Evaluate on 2025/26 in date order. Keep the model fixed while updating form after each completed match day. This simulates predicting one round at a time.
5. Compare the model with always predicting a home win on the same fixtures. Inspect a confusion matrix to see how often the model recognises draws.

**Accuracy** is the share of correct predictions. **Error rate** is one minus accuracy. The results table will be populated after the experiment runs from this repository.

| Test measure | Result |
| --- | --- |
| Eligible fixtures | Pending |
| Always-home-win accuracy | Pending |
| Random Forest accuracy | Pending |
| Random Forest error rate | Pending |

### Interpretation and limitations

- Points per match and win rate overlap. A forest may divide importance between them, so the ranking should be read alongside the correlation heatmap.
- Five matches can reflect an unusually strong or weak run of opponents. Injuries, transfers and starting lineups are outside the initial scope.
- A season-end comparison uses the latest available historical form. It cannot account for later fixtures without refreshed data.
- Probability calibration needs separate testing. The estimates are intended for exploring football data.

## Local setup

These Windows PowerShell commands are for use **once the application files are added**. The planned entry point is `app.py`. The first data download will require internet access.

```powershell
git clone https://github.com/alibarantc/kickpredict.git
cd kickpredict
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

In VS Code, open the cloned folder and select the Python interpreter inside `.venv`. Open the local URL printed by Streamlit.

## Release checklist

- [ ] Verify league coverage and compare a calculated form record with the worked example.
- [ ] Check that changing a future score cannot affect earlier predictions.
- [ ] Run the app from a fresh clone and record the test results above.
- [ ] Add the course author details and complete the AI use statement.
- [ ] Deploy to Streamlit Community Cloud, add the public link and test it in a signed-out browser.

## References

- [Football-Data • historical league results](https://www.football-data.co.uk/data.php)
- [Football-Data • column definitions](https://www.football-data.co.uk/notes.txt)
- [pandas • rolling windows](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rolling.html)
- [scikit-learn • RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Streamlit • documentation](https://docs.streamlit.io/)

## AI use statement

ChatGPT helped interpret the assignment, explore project ideas, outline the evaluation and draft this README. It also generated and tested a separate exploratory prototype. Its results are excluded from the table above. The final statement should document any code or suggestions adopted in this repository, the tools used and the checks performed by the author.
