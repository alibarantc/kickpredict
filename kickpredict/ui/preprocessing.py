"""Tab 3: data pre-processing, with before/after views and the scale check."""
import numpy as np
import pandas as pd
import streamlit as st

from .. import charts, config
from ..data import latest_form

LABELS = charts.LABELS


def render(ctx):
    raw, matches, featured = ctx["raw"], ctx["matches"], ctx["featured"]
    eligible, model = ctx["eligible"], ctx["model"]

    st.info("Techniques are demonstrated on the whole dataset to explain the data. "
            "Every step that *learns* from the data for the model (encoding, feature "
            "ranking) is fitted on the training seasons only, inside a scikit-learn "
            "`Pipeline` (tab 5).", icon="🛡️")

    # 1 ---------------------------------------------------------------- cleaning
    st.subheader("1 · Cleaning: dates, duplicates and unplayed matches")
    st.markdown(
        "Dates arrive as `dd/mm/yyyy` text and the running season contains fixtures "
        "without a result. Dates are converted to real dates because every feature "
        "depends on the order of matches. Each step records how many rows it removed.")
    st.dataframe(pd.DataFrame(ctx["clean_log"]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.markdown(f"**Before** · `Date` dtype: `{raw['Date'].dtype}`")
    c1.dataframe(raw[["Div", "Date", "HomeTeam", "AwayTeam"]].head(3), hide_index=True)
    c2.markdown(f"**After** · `Date` dtype: `{matches['Date'].dtype}`")
    c2.dataframe(matches[["Div", "Date", "HomeTeam", "AwayTeam"]].head(3), hide_index=True)

    # 2 ------------------------------------------------ features & missing values
    st.subheader("2 · Feature construction and missing values")
    st.markdown(
        "Scores are turned into form. Each result is read from the team's own point of "
        "view and averaged over its **previous** 5 league matches "
        "(`shift(1).rolling(5)`), so a match is never part of its own inputs.")
    team, div = matches["HomeTeam"].iloc[-1], matches["Div"].iloc[-1]
    form, used = latest_form(matches, div, team)
    if form:
        c1, c2 = st.columns(2)
        c1.markdown(f"**Before:** last five results of {team}")
        c1.dataframe(used[["Date", "gs", "gc", "ppm", "win"]]
                     .assign(Date=used["Date"].dt.date)
                     .rename(columns={"gs": "scored", "gc": "conceded",
                                      "ppm": "points", "win": "won"}), hide_index=True)
        c2.markdown("**After:** the four form features")
        c2.dataframe(pd.DataFrame([form]).rename(columns=config.FORM_STATS).round(2),
                     hide_index=True)

    st.markdown("#### Missing values")
    stat_cols = [c for c in ["HST", "AST", "HS", "AS", "HPOS", "APOS"] if c in matches]
    raw_missing = matches[["FTHG", "FTAG", "FTR"] + stat_cols].isna().mean()
    st.markdown(
        "Scores and results of completed matches are never missing. **Match statistics "
        f"are missing for {raw_missing[stat_cols].max():.1%} of the matches** (ESPN did "
        "not publish them for those games).")
    st.dataframe(raw_missing.rename("share missing").to_frame().T.style.format("{:.1%}"),
                 width="stretch")
    missing_before = featured[config.NUMERIC_FEATURES].isna().sum()
    st.markdown(
        "Two different decisions follow from this:\n"
        "- **Result-based form** (goals, points, win rate) is missing only for a team's "
        "first five matches in a league (start of the data, newly promoted clubs). These "
        "rows are **dropped**: inventing an average history for a team that has none "
        "would be misleading.\n"
        "- **Shots-on-target form** needs at least 3 of the last 5 matches with "
        "statistics; otherwise it is missing. These values are **imputed with the "
        "median**, because the rest of the row is valid and the median is robust to the "
        "skewed shot counts. The median is learned from the training seasons only, by a "
        "`SimpleImputer` inside the model pipeline.")
    eligible_missing = eligible[config.NUMERIC_FEATURES].isna().sum()
    imputer = model.named_steps["prep"].named_transformers_["num"]
    medians = pd.Series(imputer.statistics_, index=config.NUMERIC_FEATURES)
    st.dataframe(pd.DataFrame({
        "missing (all matches)": missing_before,
        "missing after dropping rows": eligible_missing,
        "missing after imputation": 0,
        "training median used": medians.round(2),
    }).rename(index=LABELS).T, width="stretch")
    info = ctx["eligibility"]
    st.caption(f"{info['in scope']:,} matches in the training and test seasons → "
               f"{info['eligible']:,} with a full result-based form window for both teams.")

    # 3 --------------------------------------------------------------- correlation
    st.subheader("3 · Correlation analysis")
    corr = eligible[config.NUMERIC_FEATURES].corr()
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(charts.heatmap(corr), width="stretch")
    with c2:
        pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
                 .sort_values(key=abs, ascending=False))
        st.markdown("**Strongest pairs**\n" + "\n".join(
            f"- {LABELS[a]} ↔ {LABELS[b]}: **{v:.2f}**" for (a, b), v in pairs.head(4).items()))
        st.markdown(
            "Points per match and win rate of the same team are close to redundant, "
            "because points = 3 × wins + draws. Goals scored should relate positively and "
            "goals conceded negatively to points. Home-side and away-side variables come "
            "from different teams, so they are only weakly related.\n\n"
            "**Decision:** the redundant pair is kept. A Random Forest is not harmed by "
            "correlated inputs; it only splits the importance between them (see tab 4).")

    # 4 --------------------------------------------------------------- binning
    st.subheader("4 · Discretization: form bands")
    st.markdown(
        "Home points per match is binned into fixed, domain-based bands: **poor** "
        "(< 1.0), **average** (1.0–2.0) and **strong** (> 2.0). The edges come from "
        "football knowledge (relegation form vs. title form), not from the data, so they "
        "cannot leak test information. The bands are used to read the data; the model "
        "keeps the exact values, which hold more information.")
    bands = pd.cut(eligible["home_ppm"], [-0.01, 0.99, 2.0, 3.0],
                   labels=["poor (<1.0)", "average (1.0–2.0)", "strong (>2.0)"])
    c1, c2 = st.columns(2)
    c1.markdown("**Before:** continuous values")
    c1.dataframe(eligible["home_ppm"].describe().round(2).to_frame("home points / match").T)
    c2.markdown("**After:** share of each result per home-form band")
    table = (pd.crosstab(bands, eligible[config.TARGET], normalize="index")
             .reindex(columns=config.CLASS_ORDER, fill_value=0)
             .rename(columns=config.CLASS_NAMES))
    c2.dataframe(table.style.format("{:.0%}"), width="stretch")
    st.markdown(
        f"Reading the bands: with **strong** home form the home side wins "
        f"{table.iloc[2, 0]:.0%} of matches; with **poor** home form only "
        f"{table.iloc[0, 0]:.0%}, while away wins reach "
        f"{table.iloc[0, 2]:.0%}. Form clearly shifts the odds, but no band makes "
        "one result certain.")

    # 5 --------------------------------------------------------------- encoding
    st.subheader("5 · One-hot encoding of the league")
    st.markdown(
        "`Div` is a categorical variable with 6 values, so it is one-hot encoded into one "
        "0/1 column per league. The encoder is fitted on the training rows inside the "
        "pipeline with `handle_unknown='ignore'`.")
    prep = model.named_steps["prep"]
    example = eligible.drop_duplicates("Div")[config.FEATURES]
    encoded = pd.DataFrame(prep.transform(example), columns=prep.get_feature_names_out())
    c1, c2 = st.columns([1, 3])
    c1.markdown("**Before**")
    c1.dataframe(example[["Div"]], hide_index=True)
    c2.markdown("**After** (league columns)")
    c2.dataframe(encoded.filter(like="Div_").astype(int), hide_index=True)

    # scale check -------------------------------------------------------------
    st.subheader("Scale check and normalization decision")
    ranges = eligible[config.NUMERIC_FEATURES].agg(["min", "max"]).T
    ranges["range"] = ranges["max"] - ranges["min"]
    st.dataframe(ranges.rename(index=LABELS).round(2).T, width="stretch")
    st.success(
        "**Decision: no normalization.** Win rates lie in [0, 1], points in [0, 3] and "
        f"goal averages up to {ranges['max'].max():.1f}, so the scales differ. The model "
        "is a Random Forest, which splits one variable at a time at a threshold; "
        "rescaling a variable does not change which split is best. Normalization would "
        "be required for a distance-based model such as kNN.", icon="✅")
