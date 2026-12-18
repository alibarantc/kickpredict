"""Tab 4: feature importance and selection (training seasons only)."""
import streamlit as st

from .. import charts, config
from ..model import chi2_scores, evaluate, forest_importance

LABELS = charts.LABELS


def render(ctx):
    X_train, y_train = ctx["X_train"], ctx["y_train"]
    X_test, y_test = ctx["X_test"], ctx["y_test"]
    metrics = ctx["metrics"]

    st.markdown(
        f"Both techniques are computed on the **training seasons only** "
        f"({ctx['train_label']}, {len(X_train):,} matches). The test season is not used "
        "to rank features.")
    imp = forest_importance(ctx["model"])
    chi = chi2_scores(X_train, y_train)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Random Forest importance")
        st.caption("Mean decrease in Gini impurity; the one-hot league columns are summed.")
        st.plotly_chart(charts.ranking_bar(imp, "importance", "Random Forest importance"),
                        width="stretch")
        st.dataframe(imp.assign(feature=imp["feature"].map(LABELS))
                     .style.format({"importance": "{:.3f}"}),
                     hide_index=True, width="stretch")
    with c2:
        st.subheader("Chi-squared test")
        st.caption("Chi² between each non-negative form value and FTR (as in SelectKBest(chi2)).")
        st.plotly_chart(charts.ranking_bar(chi, "chi2", "Chi-squared score", color="#f59e0b"),
                        width="stretch")
        st.dataframe(chi.assign(feature=chi["feature"].map(LABELS))
                     .style.format({"chi2": "{:.2f}", "p_value": "{:.1e}"}),
                     hide_index=True, width="stretch")

    st.subheader("Interpretation")
    top_rf = ", ".join(LABELS[f] for f in imp["feature"].head(3))
    top_chi = ", ".join(LABELS[f] for f in chi["feature"].head(3))
    low_rf = LABELS[imp["feature"].iloc[-1]]
    st.markdown(
        "**Why these two techniques:** all form values are numeric and non-negative, so "
        "the chi-squared test applies; Random Forest importance belongs to the model we "
        "use. Chi² looks at one variable at a time, while the forest also captures "
        "interactions between variables.\n\n"
        f"- **Most important for the forest:** {top_rf}\n"
        f"- **Highest chi² scores:** {top_chi}\n"
        f"- **Least important for the forest:** {low_rf}\n\n"
        "**What this means:** shots on target and goals scored rank high in both "
        "methods. Creating chances is a more stable sign of quality than the result of "
        "five matches, which luck can swing. Points per match ranks high, but the win "
        "rate ranks low. The heatmap in tab 3 explains this: the two are almost the "
        "same variable (r ≈ 0.97), so the forest uses one and the other adds little. "
        "Home and away variables appear in pairs at similar positions, so both teams' "
        "form matters, as the box plots suggested. The league adds little on its own. "
        "Small p-values only show that a relationship exists; they do not mean it is "
        "strong.")

    st.subheader("Feature selection: top-k features vs. all features")
    k = st.slider("Number of top features (ranked by forest importance)", 2,
                  len(config.FEATURES), 4)
    selected = tuple(imp["feature"].head(k))
    small = ctx["train"](selected)
    small_acc = evaluate(small, X_test[list(selected)], y_test)["accuracy"]
    c1, c2 = st.columns(2)
    c1.metric(f"Accuracy with top {k}", f"{small_acc:.1%}",
              delta=f"{(small_acc - metrics['accuracy']) * 100:+.1f} pts vs. all features")
    c2.metric(f"Accuracy with all {len(config.FEATURES)}", f"{metrics['accuracy']:.1%}")
    st.caption("Selected: " + ", ".join(LABELS[f] for f in selected) + ". The final model "
               "keeps all features; this comparison shows whether the weaker ones add "
               "anything.")
