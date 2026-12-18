"""Plotly chart helpers with one shared dark style."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from . import config

GREEN = "#22c55e"
AMBER = "#f59e0b"
CLASS_COLORS = {"H": GREEN, "D": "#94a3b8", "A": AMBER}
CLASS_COLOR_BY_NAME = {config.CLASS_NAMES[k]: v for k, v in CLASS_COLORS.items()}

LABELS = {
    "home_gs": "Home: goals scored / match", "home_gc": "Home: goals conceded / match",
    "home_ppm": "Home: points / match", "home_win": "Home: win rate",
    "away_gs": "Away: goals scored / match", "away_gc": "Away: goals conceded / match",
    "away_ppm": "Away: points / match", "away_win": "Away: win rate",
    "home_sot": "Home: shots on target / match", "away_sot": "Away: shots on target / match",
    "Div": "League",
}


def style(fig: go.Figure, height=380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=50, b=10),
        font=dict(size=13), legend_title_text="",
        title_font=dict(size=16))
    fig.update_xaxes(gridcolor="#1f2a44")
    fig.update_yaxes(gridcolor="#1f2a44")
    return fig


def with_result_names(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(Result=df[config.TARGET].map(config.CLASS_NAMES))


def class_bar(counts: pd.Series, title: str) -> go.Figure:
    names = [config.CLASS_NAMES[c] for c in counts.index]
    fig = go.Figure(go.Bar(
        x=names, y=counts.values, marker_color=[CLASS_COLORS[c] for c in counts.index],
        text=[f"{v:,}<br>{v / counts.sum():.0%}" for v in counts.values],
        textposition="outside"))
    fig.update_layout(title=title, yaxis_title="Number of matches", xaxis_title="Result")
    return style(fig)


def histogram(df: pd.DataFrame, var: str) -> go.Figure:
    fig = px.histogram(df, x=var, nbins=int(df[var].max() / 0.2) + 1,
                       color_discrete_sequence=[GREEN],
                       labels={var: LABELS[var]})
    fig.update_traces(marker_line_color="#0b1120", marker_line_width=1)
    fig.update_layout(title=f"Distribution of {LABELS[var].lower()}",
                      yaxis_title="Number of matches", bargap=0.05)
    return style(fig)


def box_by_result(df: pd.DataFrame, var: str) -> go.Figure:
    data = with_result_names(df)
    fig = px.box(data, x="Result", y=var, color="Result",
                 category_orders={"Result": list(config.CLASS_NAMES.values())},
                 color_discrete_map=CLASS_COLOR_BY_NAME, labels={var: LABELS[var]})
    fig.update_layout(title=f"{LABELS[var]} by full-time result", showlegend=False,
                      xaxis_title="Full-time result")
    return style(fig)


def scatter_form(df: pd.DataFrame, x="home_ppm", y="away_ppm", n=2500) -> go.Figure:
    sample = with_result_names(df.sample(min(n, len(df)), random_state=config.RANDOM_STATE))
    rng = np.random.default_rng(0)
    # Values repeat in steps of 0.2, so a small jitter keeps points visible.
    sample = sample.assign(_x=sample[x] + rng.uniform(-0.08, 0.08, len(sample)),
                           _y=sample[y] + rng.uniform(-0.08, 0.08, len(sample)))
    fig = px.scatter(sample, x="_x", y="_y", color="Result", opacity=0.55,
                     category_orders={"Result": list(config.CLASS_NAMES.values())},
                     color_discrete_map=CLASS_COLOR_BY_NAME,
                     hover_data={"HomeTeam": True, "AwayTeam": True, "_x": False,
                                 "_y": False, x: ":.2f", y: ":.2f"})
    fig.update_traces(marker_size=6)
    fig.update_layout(title="Home form vs. away form, coloured by result",
                      xaxis_title=LABELS[x], yaxis_title=LABELS[y])
    return style(fig, height=460)


def heatmap(corr: pd.DataFrame) -> go.Figure:
    names = [LABELS[c] for c in corr.columns]
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=names, y=names, zmin=-1, zmax=1, colorscale="RdBu_r",
        text=corr.round(2).values, texttemplate="%{text}", textfont_size=11))
    fig.update_layout(title="Pearson correlation of the numeric predictors")
    fig.update_yaxes(autorange="reversed")
    return style(fig, height=520)


def ranking_bar(df: pd.DataFrame, value: str, title: str, color=GREEN) -> go.Figure:
    data = df.assign(label=df["feature"].map(LABELS)).iloc[::-1]
    fig = go.Figure(go.Bar(x=data[value], y=data["label"], orientation="h",
                           marker_color=color, text=data[value].round(3),
                           textposition="outside", cliponaxis=False))
    fig.update_layout(title=title, xaxis_title=value,
                      xaxis_range=[0, data[value].max() * 1.18])
    return style(fig, height=400)


def confusion(cm: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=cm.values, x=list(cm.columns), y=list(cm.index), colorscale="Greens",
        text=cm.values, texttemplate="%{text}", showscale=False))
    fig.update_layout(title="Confusion matrix (test season)")
    fig.update_yaxes(autorange="reversed")
    return style(fig, height=330)


def probability_bar(probs: pd.Series, home: str, away: str) -> go.Figure:
    names = {"H": f"{home} win", "D": "Draw", "A": f"{away} win"}
    fig = go.Figure()
    for cls in config.CLASS_ORDER:
        fig.add_trace(go.Bar(
            x=[probs[cls]], y=[""], orientation="h", name=names[cls],
            marker_color=CLASS_COLORS[cls], text=f"{probs[cls]:.0%}",
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#0b1120", size=15),
            hovertemplate=f"{names[cls]}: %{{x:.1%}}<extra></extra>"))
    fig.update_layout(barmode="stack", xaxis=dict(range=[0, 1], visible=False),
                      legend=dict(orientation="h", y=-0.3, traceorder="normal"))
    return style(fig, height=150)


def form_radar(home_form: dict, away_form: dict, home: str, away: str) -> go.Figure:
    """Both teams' form on a 0-1 scale (goals / 3, points / 3, shots on target / 8)."""
    axes = ["Goals scored", "Few goals conceded", "Points", "Win rate", "Shots on target"]

    def scaled(f):
        sot = f.get("sot")
        sot = 0 if sot is None or sot != sot else min(sot / 8, 1)
        return [min(f["gs"] / 3, 1), max(1 - f["gc"] / 3, 0), f["ppm"] / 3, f["win"], sot]

    fig = go.Figure()
    for name, form, color in ((home, home_form, GREEN), (away, away_form, AMBER)):
        values = scaled(form)
        fig.add_trace(go.Scatterpolar(r=values + values[:1], theta=axes + axes[:1],
                                      fill="toself", name=name, line_color=color,
                                      opacity=0.75))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                 radialaxis=dict(range=[0, 1], showticklabels=False,
                                                 gridcolor="#1f2a44"),
                                 angularaxis=dict(gridcolor="#1f2a44")),
                      title="Last-5 form profile")
    return style(fig, height=380)
