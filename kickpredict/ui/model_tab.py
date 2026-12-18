"""Tab 5: classification model, split, pipeline and test performance."""
import streamlit as st

from .. import charts


def render(ctx):
    X_train, X_test, metrics = ctx["X_train"], ctx["X_test"], ctx["metrics"]
    total = len(X_train) + len(X_test)
    left, right = st.columns([3, 2])

    with left:
        st.subheader("Chronological train / test split")
        st.markdown(
            "Matches happen in time order. A random 80/20 split would let the model learn "
            "from matches played *after* the ones it is tested on. The split is therefore "
            f"**by season**: train on {ctx['train_label']} "
            f"(**{len(X_train):,}** matches, {len(X_train) / total:.0%}) and test on "
            f"{ctx['test_label']} (**{len(X_test):,}** matches, {len(X_test) / total:.0%}).")

        st.subheader("Why a Random Forest?")
        st.markdown(
            "- It combines conditions such as *strong home attack* **and** *leaky away "
            "defence* without us writing them by hand.\n"
            "- It needs no normalization (scale check in tab 3) and handles numeric and "
            "one-hot encoded inputs together.\n"
            "- It returns class probabilities, which the prediction tab shows.\n"
            "- It provides feature importances (tab 4).\n\n"
            "Settings: 400 trees, `min_samples_leaf=20` so that leaves cannot memorise "
            "single matches (football results are noisy), `max_features='sqrt'`, "
            "`random_state=42`.")

        st.subheader("Leakage-free pipeline")
        st.code(
            "model = Pipeline([\n"
            "    ('prep', ColumnTransformer([\n"
            "        ('num', SimpleImputer(strategy='median'), NUMERIC_FEATURES),\n"
            "        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Div'])])),\n"
            "    ('classifier', RandomForestClassifier(\n"
            "        n_estimators=400, min_samples_leaf=20, random_state=42))])\n\n"
            "model.fit(X_train, y_train)    # imputer, encoder and forest: training seasons only\n"
            "y_pred = model.predict(X_test)  # same fitted steps applied to the test season",
            language="python")
        st.markdown(
            "Form values are computed only from matches played **before** each fixture, "
            "so no input contains the result it is used to predict. The same fitted "
            "pipeline is applied to the test season and to the user's input in tab 6.")

    with right:
        st.subheader("Test-set performance")
        m1, m2 = st.columns(2)
        m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        m2.metric("Error rate", f"{metrics['error_rate']:.1%}")
        m1.metric("Baseline: always home win", f"{metrics['baseline_accuracy']:.1%}")
        m2.metric("Random guess", "33.3%")
        st.plotly_chart(charts.confusion(metrics["confusion"]), width="stretch")
        share = metrics["pred_share"]
        st.caption(f"Share of predicted classes: home win {share['H']:.0%}, "
                   f"draw {share['D']:.0%}, away win {share['A']:.0%}.")

    st.subheader("Reading the result honestly")
    better = metrics["accuracy"] > metrics["baseline_accuracy"]
    st.markdown(
        f"The model is right in **{metrics['accuracy']:.1%}** of the test matches, "
        f"against **{metrics['baseline_accuracy']:.1%}** for always predicting a home win "
        f"and 33.3% for guessing. It {'beats' if better else 'does not beat'} the "
        "home-win baseline. Look at the draw column of the confusion matrix: a draw is "
        "rarely the single most likely outcome, so the model seldom predicts one. These "
        "numbers come straight from the test season and are not tuned on it.")
