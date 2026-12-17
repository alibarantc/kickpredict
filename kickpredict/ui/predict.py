"""Tab 6: make a prediction for a fixture."""
import pandas as pd
import streamlit as st

from .. import charts, config
from ..data import latest_form

AUTO = "Pick two teams (form filled in automatically)"
MANUAL = "What-if: enter the last-5 results yourself"


def _manual_inputs(col, side, defaults):
    col.markdown(f"**{side.title()} team · last 5 matches**")
    wins = col.slider("Wins", 0, 5, defaults[0], key=f"{side}_w")
    draws = col.slider("Draws", 0, 5 - wins, min(defaults[1], 5 - wins), key=f"{side}_d")
    scored = col.number_input("Goals scored (total)", 0, 30, defaults[2], key=f"{side}_gs")
    conceded = col.number_input("Goals conceded (total)", 0, 30, defaults[3], key=f"{side}_gc")
    return {"gs": scored / 5, "gc": conceded / 5, "ppm": (3 * wins + draws) / 5,
            "win": wins / 5}


def _show_result(model, league, forms, home, away, used=None):
    row = {f"{side}_{stat}": forms[side][stat]
           for side in ("home", "away") for stat in config.FORM_STATS}
    row["Div"] = league
    X_new = pd.DataFrame([row])[config.FEATURES]
    # The same fitted pipeline as in training: encoding + forest.
    probs = pd.Series(model.predict_proba(X_new)[0], index=model.classes_)
    probs = probs.reindex(config.CLASS_ORDER, fill_value=0)
    best = probs.idxmax()
    label = {"H": f"{home} win", "D": "Draw", "A": f"{away} win"}

    st.success(f"### Prediction: {label[best]} · {probs[best]:.0%}")
    st.plotly_chart(charts.probability_bar(probs, home, away), width="stretch")
    m1, m2, m3 = st.columns(3)
    m1.metric(label["H"], f"{probs['H']:.1%}")
    m2.metric(label["D"], f"{probs['D']:.1%}")
    m3.metric(label["A"], f"{probs['A']:.1%}")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(charts.form_radar(forms["home"], forms["away"], home, away),
                        width="stretch")
    with c2:
        st.markdown("**Inputs passed to the model**")
        st.dataframe(pd.DataFrame({
            "": list(config.FORM_STATS.values()),
            home: [round(forms["home"][s], 2) for s in config.FORM_STATS],
            away: [round(forms["away"][s], 2) for s in config.FORM_STATS],
        }), hide_index=True, width="stretch")
    if used:
        with st.expander("Matches behind the form"):
            for name, matches in used.items():
                st.markdown(f"**{name}**")
                st.dataframe(matches[["Date", "gs", "gc"]]
                             .assign(Date=matches["Date"].dt.date)
                             .rename(columns={"gs": "scored", "gc": "conceded"}),
                             hide_index=True)


def render(ctx):
    matches, model, metrics = ctx["matches"], ctx["model"], ctx["metrics"]
    left, right = st.columns([3, 1])

    with right:
        st.metric("Model accuracy", f"{metrics['accuracy']:.1%}")
        st.metric("Error rate", f"{metrics['error_rate']:.1%}")
        st.caption(f"Measured on the {ctx['test_label']} test season. It describes many "
                   "matches, not how certain one prediction is.")
        st.caption(f"Form data up to **{matches['Date'].max():%d %b %Y}**.")

    with left:
        st.subheader("Predict a fixture")
        leagues = list(config.LEAGUES)
        league = st.selectbox("League", leagues, index=leagues.index("T1"),
                              format_func=config.LEAGUES.get)
        mode = st.radio("Input", [AUTO, MANUAL], horizontal=True)

        in_league = matches[matches["Div"] == league]
        latest = in_league[in_league["Season"] == in_league["Season"].max()]
        teams = sorted(set(latest["HomeTeam"]) | set(latest["AwayTeam"]))

        with st.form("predict"):
            c1, c2 = st.columns(2)
            if mode == AUTO:
                home = c1.selectbox("Home team", teams, index=0)
                away = c2.selectbox("Away team", teams, index=min(1, len(teams) - 1))
            else:
                manual = {"home": _manual_inputs(c1, "home", (3, 1, 8, 4)),
                          "away": _manual_inputs(c2, "away", (1, 2, 5, 7))}
            submitted = st.form_submit_button("Predict", type="primary",
                                              width="stretch")

    if not submitted:
        st.caption("Choose the inputs and press **Predict**.")
        return

    if mode == MANUAL:
        _show_result(model, league, manual, "Home team", "Away team")
        return
    if home == away:
        st.warning("Choose two different teams.")
        return
    form_h, used_h = latest_form(matches, league, home)
    form_a, used_a = latest_form(matches, league, away)
    if form_h is None or form_a is None:
        short = home if form_h is None else away
        st.warning(f"{short} has fewer than {config.WINDOW} league matches in the data, "
                   "so its form cannot be computed yet.")
        return
    _show_result(model, league, {"home": form_h, "away": form_a}, home, away,
                 used={home: used_h, away: used_a})
