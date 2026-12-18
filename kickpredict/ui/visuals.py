"""Tab 2: data visualization (histogram, box plot, scatter plot)."""
import streamlit as st

from .. import charts, config

LABELS = charts.LABELS


def render(ctx):
    eligible = ctx["eligible"]
    st.caption("Charts use all eligible matches. This is exploration only and does not "
               "change the data the model is trained on.")

    st.subheader("Histogram: how is recent form distributed?")
    c1, c2 = st.columns([3, 2])
    with c1:
        var = st.selectbox("Variable", config.NUMERIC_FEATURES, index=0,
                           format_func=LABELS.get, key="hist_var")
        st.plotly_chart(charts.histogram(eligible, var), width="stretch")
    with c2:
        s = eligible[var]
        st.markdown(
            f"**What it shows:** how often each value of *{LABELS[var].lower()}* occurs "
            f"(mean {s.mean():.2f}, median {s.median():.2f}, skewness {s.skew():.2f}).\n\n"
            "**What we observe:** every value is an average of 5 matches, so it moves in "
            "steps of 0.2 and the distribution is discrete. A positive skewness means a "
            "long right tail: a few dominant teams score (or collect points) far more "
            "than the rest.\n\n"
            "**What it means for the model:** extreme values come from genuinely strong "
            "or weak teams, so they carry information and are kept. A Random Forest "
            "splits on thresholds, so skewness does not need to be corrected.")

    st.subheader("Box plot: does form differ between results?")
    c1, c2 = st.columns([3, 2])
    with c1:
        var_b = st.selectbox("Variable", config.NUMERIC_FEATURES, index=2,
                             format_func=LABELS.get, key="box_var")
        st.plotly_chart(charts.box_by_result(eligible, var_b), width="stretch")
    with c2:
        med = eligible.groupby(config.TARGET)[var_b].median().reindex(config.CLASS_ORDER)
        st.markdown(
            f"**What it shows:** the spread of *{LABELS[var_b].lower()}* for matches "
            f"that ended in a home win, draw or away win. Medians: home win "
            f"{med['H']:.2f}, draw {med['D']:.2f}, away win {med['A']:.2f}.\n\n"
            "**What we observe:** the medians shift in the expected direction: better "
            "home form goes with home wins, better away form with away wins (try "
            "*Away: points / match*). The boxes still overlap heavily.\n\n"
            "**What it means for the model:** form carries a real but weak signal. No "
            "single variable separates the three classes, and draws sit between home and "
            "away wins, which makes them the hardest class.")

    st.subheader("Scatter plot: home form against away form")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(charts.scatter_form(eligible), width="stretch")
    with c2:
        st.markdown(
            "**What it shows:** each point is one match (random sample of 2,500; a small "
            "jitter is added because values repeat). The x-axis is the home team's points "
            "per match over its last five games, the y-axis the away team's. Hover over a "
            "point to see the teams.\n\n"
            "**What we observe:** home wins (green) are denser where an in-form home side "
            "meets an out-of-form visitor (bottom right) and away wins (amber) in the "
            "opposite corner (top left). The large centre is thoroughly mixed, and grey "
            "draws appear almost everywhere.\n\n"
            "**What it means for the model:** the *difference* between the two teams "
            "matters more than either value alone. A forest can combine both variables, "
            "but because much of the plane is mixed we should expect a modest accuracy.")
