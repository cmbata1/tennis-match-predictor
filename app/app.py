import streamlit as st
import pandas as pd, joblib
from pathlib import Path

def safe_prob(model, X):
    """Return a probability for class 1 robustly across model types/shapes."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        # 2-class: use P(class=1)
        if getattr(proba, "ndim", 2) == 2 and proba.shape[1] == 2:
            return float(proba[:, 1][0])
        # 1-column or 1-d: best effort
        if getattr(proba, "ndim", 1) == 1:
            return float(proba[0])
        if proba.shape[1] == 1:
            return float(proba[:, 0][0])
    # Fallbacks
    if hasattr(model, "decision_function"):
        try:
            from math import exp
            score = float(model.decision_function(X)[0])
            # sigmoid
            return 1.0 / (1.0 + exp(-score))
        except Exception:
            pass
    # Last resort: use hard prediction as 0/1
    pred = int(model.predict(X)[0])
    return float(pred)

st.set_page_config(page_title="Tennis Match Predictor", layout="centered")
st.title("🎾 Tennis Match Predictor")

feat_path = Path("data/processed/train_features.csv")
agg_path = Path("data/processed/player_aggregates.csv")
model_path = Path("models/rf_baseline.joblib")

if not feat_path.exists() or not model_path.exists():
    st.info(
        "First run: build dataset and train model.\n"
        "`python src/build_dataset.py` then `python src/train.py`"
    )
else:
    df = pd.read_csv(feat_path)
    bundle = joblib.load(model_path)
    model, FEATURES = bundle["model"], bundle["features"]

    # Try to load aggregates (lets us synthesize 'any two players')
    aggs = pd.read_csv(agg_path) if agg_path.exists() else None
    if aggs is not None and "elo_overall" in aggs.columns:
        aggs_sorted = aggs.sort_values("elo_overall", ascending=False)
        players = [
            f"{row['player']} (ELO {row['elo_overall']:.0f})"
            for _, row in aggs_sorted.iterrows()
        ]
        # When you later need just the raw player name (without ELO),
        # split on the first " (" to extract it:
        def clean_name(label): return label.split(" (")[0]
    else:
        players = sorted(set(df["p1"]).union(set(df["p2"])))
        def clean_name(label): return label



    # UI controls
    c1, c2, c3 = st.columns([1,1,1])
    p1 = clean_name(c1.selectbox("Player 1", players, index=0))
    p2 = clean_name(c2.selectbox("Player 2", players, index=1 if len(players) > 1 else 0))
    surface_choice = c3.selectbox("Surface", ["Hard", "Clay", "Grass"], index=0)
    surface_idx = {"Hard": 0, "Clay": 1, "Grass": 2}[surface_choice]

    def synth_from_aggs(p1, p2):
        """Synthesize a single-row feature vector from aggregates only for the columns the model uses."""
        if aggs is None:
            return None

        a = aggs[aggs["player"] == p1]
        b = aggs[aggs["player"] == p2]
        if a.empty or b.empty:
            return None
        a, b = a.iloc[0], b.iloc[0]

        vals = {f: 0 for f in FEATURES}

        # Rank/age/hand (if model expects them)
        if "rank_diff" in vals:
            vals["rank_diff"] = b.get("rank_mean", 100) - a.get("rank_mean", 100)
        if "rank_ratio" in vals:
            vals["rank_ratio"] = (b.get("rank_mean", 100) + 1) / (a.get("rank_mean", 100) + 1)
        if "age_diff" in vals:
            vals["age_diff"] = a.get("age_mean", 25) - b.get("age_mean", 25)
        if "hand_diff" in vals:
            vals["hand_diff"] = a.get("hand", 0) - b.get("hand", 0)

        # Surface one-hots (from picker)
        for s in [0, 1, 2]:
            key = f"surface_{s}"
            if key in vals:
                vals[key] = 1 if s == surface_idx else 0

        # ELO diff if model expects it and aggregates have it
        if "elo_diff" in vals and "elo_overall" in a and "elo_overall" in b:
            vals["elo_diff"] = float(a["elo_overall"]) - float(b["elo_overall"])

        return pd.DataFrame([vals])[FEATURES]


    # Try aggregate synthesis first (works for 'any two'); fallback to historical H2H rows
    x = synth_from_aggs(p1, p2)
    if x is None:
        pair = df[
            ((df["p1"] == p1) & (df["p2"] == p2))
            | ((df["p1"] == p2) & (df["p2"] == p1))
        ]
        if pair.empty:
            st.warning(
                "No data to build features for this pair. "
                "Try different players or build aggregates."
            )
            st.stop()

        feats = pair.copy()
        flip = (feats["p1"] != p1).astype(int)

        # Only flip columns that are truly directional diffs or surface one-hots the model uses
        diff_cols = [
            c for c in FEATURES
            if c.endswith("_diff") or c.startswith("surface_") or c in ["rank_ratio"]
        ]
        for c in diff_cols:
            if c in feats.columns:
                feats.loc[flip == 1, c] = -feats.loc[flip == 1, c]

        x = feats[FEATURES].mean().to_frame().T

    # Predict
    prob = safe_prob(model, x)
    st.metric(label=f"Win probability for {p1}", value=f"{prob*100:.1f}%")

    # Show only the columns the model actually uses, and hide zero-only noise
    with st.expander("Feature vector used by the model"):
        vec = x[FEATURES].copy()
        # Drop columns that are exactly zero (optional, keeps the view clean)
        nonzero = vec.loc[:, (vec != 0).any(axis=0)]
        # If that removed everything, just show the full vector
        to_show = nonzero if nonzero.shape[1] > 0 else vec
        # Display as a vertical key/value table
        st.dataframe(to_show.T.rename(columns={0: "value"}))
