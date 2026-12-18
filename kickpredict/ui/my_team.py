"""Extra tab: follow your favourite team (not part of the assignment's six tabs)."""
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import charts, config
from ..data import latest_form, team_view
from .predict import predict_probs, upcoming_fixtures

RESULT_COLORS = {"W": charts.GREEN, "D": "#94a3b8", "L": "#ef4444"}


def standings(matches: pd.DataFrame, league: str) -> pd.DataFrame:
    """League table of the latest season in the data, computed from the results."""
    in_league = matches[matches["Div"] == league]
    season = in_league["Season"].max()
    long = team_view(in_league[in_league["Season"] == season])
    table = long.groupby("team").agg(
        P=("gs", "size"), W=("win", "sum"),
        D=("ppm", lambda s: (s == 1).sum()), GF=("gs", "sum"), GA=("gc", "sum"),
        Pts=("ppm", "sum"))
    table["L"] = table["P"] - table["W"] - table["D"]
    table["GD"] = table["GF"] - table["GA"]
    table = table.astype(int).sort_values(["Pts", "GD", "GF"], ascending=False)
    table.insert(0, "Pos", range(1, len(table) + 1))
    return table[["Pos", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"]], season


def _badges(results):
    spans = "".join(
        f'<span style="display:inline-block;width:34px;height:34px;line-height:34px;'
        f'margin-right:6px;border-radius:8px;text-align:center;font-weight:800;'
        f'color:#0b1120;background:{RESULT_COLORS[r]}">{r}</span>' for r in results)
    st.markdown(spans, unsafe_allow_html=True)


def picker(matches: pd.DataFrame):
    """Sidebar selector. The choice is kept in the page URL, so a bookmark remembers it."""
    params = st.query_params
    leagues = list(config.LEAGUES)
    league = params.get("league", "T1")
    league = league if league in leagues else "T1"
    st.markdown("### ⭐ My team")
    league = st.selectbox("League", leagues, index=leagues.index(league),
                          format_func=config.LEAGUES.get, key="fav_league_box")
    in_league = matches[matches["Div"] == league]
    current = in_league[in_league["Season"] == in_league["Season"].max()]
    teams = sorted(set(current["HomeTeam"]) | set(current["AwayTeam"]))
    team = params.get("team")
    team = st.selectbox("Team", teams, index=teams.index(team) if team in teams else 0,
                        key="fav_team_box")
    st.query_params.update({"league": league, "team": team})
    return league, team


def render(ctx):
    league, team = ctx["fav_league"], ctx["fav_team"]
    matches, model = ctx["matches"], ctx["model"]
    st.caption("An extra page for fans: choose your team in the sidebar. Everything here "
               "is computed from the same match data as the rest of the app.")

    table, season = standings(matches, league)
    row = table.loc[team]
    long = team_view(matches[matches["Div"] == league])
    games = long[long["team"] == team].copy()
    games["result"] = games.apply(
        lambda r: "W" if r.gs > r.gc else "L" if r.gs < r.gc else "D", axis=1)

    st.markdown(f"## {html.escape(team)}")
    st.caption(f"{config.LEAGUES[league]} · season {config.season_label(season)}")
    c = st.columns(5)
    c[0].metric("Position", f"{row['Pos']} / {len(table)}")
    c[1].metric("Points", row["Pts"])
    c[2].metric("W-D-L", f"{row['W']}-{row['D']}-{row['L']}")
    c[3].metric("Goals", f"{row['GF']}:{row['GA']}")
    c[4].metric("Goal difference", f"{row['GD']:+d}")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Last 5 league matches")
        last5 = games.tail(5)
        _badges(last5["result"].tolist())
        st.caption("Oldest → newest. The table below lists the newest first.")
        opp = matches.set_index("match_id")
        shown = last5.assign(
            opponent=[opp.loc[m, "AwayTeam"] if opp.loc[m, "HomeTeam"] == team
                      else opp.loc[m, "HomeTeam"] for m in last5["match_id"]],
            venue=[("H" if opp.loc[m, "HomeTeam"] == team else "A") for m in last5["match_id"]],
            score=[f"{int(a)}–{int(b)}" for a, b in zip(last5["gs"], last5["gc"])],
            date=last5["Date"].dt.date)
        st.dataframe(shown[["date", "venue", "opponent", "score", "result"]].iloc[::-1],
                     hide_index=True, width="stretch")
    with right:
        st.markdown("#### Next match")
        fixtures = upcoming_fixtures(ctx["raw"], league)
        nxt = fixtures[(fixtures["HomeTeam"] == team) | (fixtures["AwayTeam"] == team)]
        if nxt.empty:
            st.info("No upcoming league match in the stored data.")
        else:
            fx = nxt.iloc[0]
            home, away = fx["HomeTeam"], fx["AwayTeam"]
            st.markdown(f"**{fx['Date']:%a %d %b %Y}** · {home} vs {away}")
            form_h, _ = latest_form(matches, league, home)
            form_a, _ = latest_form(matches, league, away)
            if form_h is None or form_a is None:
                st.info("Not enough earlier matches to predict this fixture.")
            else:
                probs = predict_probs(model, league, {"home": form_h, "away": form_a})
                st.plotly_chart(charts.probability_bar(probs, home, away), width="stretch")
                ours = "H" if home == team else "A"
                st.metric(f"Chance that {team} wins", f"{probs[ours]:.0%}")
                st.caption(f"Model accuracy on the test season: "
                           f"{ctx['metrics']['accuracy']:.1%}.")

    st.markdown("#### Points over the season")
    this = games[games["Date"] >= pd.Timestamp(f"20{season[:2]}-07-01")]
    fig = go.Figure(go.Scatter(x=this["Date"], y=this["ppm"].cumsum(), mode="lines+markers",
                               line=dict(color=charts.GREEN, width=3),
                               marker=dict(color=[RESULT_COLORS[r] for r in this["result"]],
                                           size=9)))
    fig.update_layout(title=f"Cumulative points, {config.season_label(season)}",
                      yaxis_title="Points", xaxis_title="")
    st.plotly_chart(charts.style(fig, height=320), width="stretch")

    st.markdown(f"#### {config.LEAGUES[league]} table")
    st.dataframe(table.style.apply(
        lambda r: ["background-color: #14532d" if r.name == team else "" for _ in r], axis=1),
        width="stretch", height=420)
