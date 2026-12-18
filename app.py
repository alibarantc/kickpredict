"""Predictive Football: predict football results from recent form.

Run locally:  streamlit run app.py
Each tab lives in kickpredict/ui/; this file loads the data, trains the model
once (cached) and lays out the page.
"""
import os

import streamlit as st

from kickpredict import config
from kickpredict.data import build_dataset
from kickpredict.model import evaluate, make_pipeline, modelling_rows, split
from kickpredict.ui import (importance, model_tab, my_team, overview, predict, preprocessing,
                            style, visuals)

st.set_page_config(page_title="Predictive Football", page_icon="⚽", layout="wide")
style.inject()

# Set only when the app is run on generated sample files to check the layout.
DEMO = os.environ.get("KICKPREDICT_DEMO") == "1"


@st.cache_data(show_spinner="Loading match data...")
def load_data():
    return build_dataset()


@st.cache_resource(show_spinner="Training the Random Forest...")
def train_model(features: tuple, data_version: str):
    """Fit the pipeline on the training seasons only. Cached per feature set."""
    model = make_pipeline(list(features))
    model.fit(X_train[list(features)], y_train)
    return model


try:
    raw, matches, featured, clean_log = load_data()
except FileNotFoundError as error:
    st.error(f"No match data found. {error}")
    st.stop()

eligible, eligibility = modelling_rows(featured)
X_train, X_test, y_train, y_test = split(eligible)
data_version = f"{len(matches)}-{matches['Date'].max():%Y%m%d}"
model = train_model(tuple(config.FEATURES), data_version)
metrics = evaluate(model, X_test, y_test)

ctx = {
    "raw": raw, "matches": matches, "featured": featured, "clean_log": clean_log,
    "eligible": eligible, "eligibility": eligibility,
    "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
    "model": model, "metrics": metrics,
    "train": lambda features: train_model(tuple(features), data_version),
    "train_label": ", ".join(config.season_label(s) for s in config.TRAIN_SEASONS),
    "test_label": ", ".join(config.season_label(s) for s in config.TEST_SEASONS),
    "source_name": config.SOURCE_NAME,
    "source_url": config.SOURCE_PAGE,
}

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## ⚽ Predictive Football")
    ctx["fav_league"], ctx["fav_team"] = my_team.picker(matches)
    st.divider()
    st.caption("Random Forest · last-5-match form · 6 European leagues")
    c1, c2 = st.columns(2)
    c1.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
    c2.metric("Error rate", f"{metrics['error_rate']:.1%}")
    st.metric("Always-home-win baseline", f"{metrics['baseline_accuracy']:.1%}",
              delta=f"{(metrics['accuracy'] - metrics['baseline_accuracy']) * 100:+.1f} "
                    "pts for the model")
    st.caption(f"Trained on {ctx['train_label']} ({len(X_train):,} matches), tested on "
               f"{ctx['test_label']} ({len(X_test):,} matches).")
    st.divider()
    st.caption(f"🟢 Data up to **{matches['Date'].max():%d %b %Y}**")
    st.caption(f"Source: [ESPN soccer scoreboards]({config.SOURCE_PAGE})")

# -------------------------------------------------------------------- page
style.hero("Predictive Football", "Can a team's last five league matches help predict its next "
           "result? Six European leagues, Random Forest, honest test results.",
           f"DATA TO {matches['Date'].max():%d %b %Y}".upper())
if DEMO:
    st.warning("**Layout preview with generated sample data.** Teams, results and every "
               "number on this page are synthetic and only show how the app will look.",
               icon="🧪")

tabs = st.tabs(["📋 Data overview", "📊 Visualization", "🧹 Pre-processing",
                "🏅 Feature importance", "🌲 Model", "🔮 Predict a match", "⭐ My team"])
pages = [overview, visuals, preprocessing, importance, model_tab, predict, my_team]
for tab, page in zip(tabs, pages):
    with tab:
        page.render(ctx)
