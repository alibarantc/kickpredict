"""Tab 1: data overview."""
import pandas as pd
import streamlit as st

from .. import charts, config


def render(ctx):
    raw, matches, eligible = ctx["raw"], ctx["matches"], ctx["eligible"]

    st.subheader("Why this problem matters")
    st.markdown(
        "Football is the world's most watched sport, and sports analytics is now part of "
        "how clubs scout, how broadcasters and journalists tell stories and how fans "
        "discuss matches. Before every fixture the first question is *who is in form?* "
        "Predictive Football measures how much a team's **recent form** alone says about the "
        "next result. It gives fans and sports journalists a transparent, data-based "
        "starting point, and a baseline that richer models (injuries, line-ups, expected "
        "goals) have to beat.")
    st.info("Predictive Football is for exploring football data. Its probabilities are not "
            "betting advice.", icon="ℹ️")

    st.subheader("Dataset")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(
            f"**Source:** [{ctx['source_name']}]({ctx['source_url']})  \n"
            f"**Leagues:** {', '.join(config.LEAGUES.values())}  \n"
            f"**Seasons:** {config.season_label(config.SEASONS[0])} – "
            f"{config.season_label(config.SEASONS[-1])} (the running season is used only "
            f"to compute up-to-date form in the prediction tab)  \n"
            "**One row = one league match.**  \n"
            "**Target variable:** `FTR`, the full-time result: **H** home win, "
            "**D** draw, **A** away win.")
    with c2:
        m1, m2 = st.columns(2)
        m1.metric("Raw rows", f"{len(raw):,}")
        m2.metric("Completed matches", f"{len(matches):,}")
        m1.metric("Matches used by the model", f"{len(eligible):,}")
        m2.metric("Latest match", f"{matches['Date'].max():%d.%m.%Y}")

    st.markdown(
        "**Predictive variables.** The source gives one row per match (score and match "
        "statistics). The predictors describe each team's form over its last 5 league "
        "matches *before* the fixture (home and away games, carried across seasons "
        "within the same league). Match statistics of the fixture itself are never used.")
    st.dataframe(pd.DataFrame({
        "variable": config.FEATURES,
        "meaning": [charts.LABELS[f] for f in config.FEATURES],
        "type": ["numeric"] * len(config.NUMERIC_FEATURES) + ["categorical"],
    }), hide_index=True, width="stretch")
    st.caption("The score and statistics of the match itself (FTHG, FTAG, HST, AST, ...) "
               "are never predictors. They are only used to update form for later matches.")

    st.subheader("Data preview")
    st.dataframe(raw.head(10), width="stretch")
    st.caption(f"Shape of the raw table: {raw.shape[0]:,} rows × {raw.shape[1]} columns")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Data types**")
        st.dataframe(raw.dtypes.astype(str).rename("dtype"), width="stretch")
    with c2:
        st.markdown("**Completed matches per league and season**")
        st.dataframe(pd.crosstab(matches["Div"].map(config.LEAGUES),
                                 matches["Season"].map(config.season_label)),
                     width="stretch")
    st.markdown("**Summary statistics (`describe()`) of the modelling table**")
    st.dataframe(eligible[config.NUMERIC_FEATURES + ["FTHG", "FTAG"]].describe().round(2),
                 width="stretch")

    st.subheader("Class distribution of the target")
    counts = eligible[config.TARGET].value_counts().reindex(config.CLASS_ORDER, fill_value=0)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(charts.class_bar(counts, "Full-time result (FTR)"),
                        width="stretch")
    with c2:
        share = counts / counts.sum()
        st.markdown(
            f"Home wins: **{share['H']:.0%}**, draws: **{share['D']:.0%}**, away wins: "
            f"**{share['A']:.0%}**.  \n\n"
            "The classes are not balanced: home advantage makes a home win the most "
            "common result. A useful model therefore has to beat the simple rule "
            "*always predict a home win*, not just random guessing (33%). Draws are "
            "expected to be the hardest class to recognise.")
