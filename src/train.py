import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from utils import PROCESSED, MODELS

AGGS_PATH = PROCESSED / "player_aggregates.csv"

# The canonical set the app can synthesize (from aggregates + surface picker)
CANON_FEATURES = [
    "rank_diff",
    "rank_ratio",
    "age_diff",
    "hand_diff",
    "surface_0",
    "surface_1",
    "surface_2",
    "elo_diff",   # added
]

def ensure_aggregates(train_features_csv: Path):
    """Ensure player_aggregates.csv exists; build if missing."""
    if AGGS_PATH.exists():
        return
    # Lazy import to avoid circulars when run as script
    from src.player_aggregates import build_player_aggregates
    build_player_aggregates(matches_path=train_features_csv, out_path=AGGS_PATH)

if __name__ == "__main__":
    df = pd.read_csv(PROCESSED / "train_features.csv")

    # Build/Load player aggregates (for ELO)
    ensure_aggregates(PROCESSED / "train_features.csv")
    aggs = pd.read_csv(AGGS_PATH)[["player", "elo_overall", "age_mean", "rank_mean", "hand"]]

    # Merge ELO onto match rows (pre-match perspective)
    df = df.copy()
    df = df.merge(aggs.rename(columns={"player": "p1", "elo_overall": "elo_p1"}), on="p1", how="left")
    df = df.merge(aggs.rename(columns={"player": "p2", "elo_overall": "elo_p2"}), on="p2", how="left")

    # Fill defaults if any
    df["elo_p1"] = df["elo_p1"].fillna(1500.0)
    df["elo_p2"] = df["elo_p2"].fillna(1500.0)
    df["elo_diff"] = df["elo_p1"] - df["elo_p2"]

    TARGET = "y"
    FEATURES = [c for c in CANON_FEATURES if c in df.columns]

    X = df[FEATURES]
    y = df[TARGET]

    # ----- Robust split: fall back to full-data train when we can't stratify -----
    can_stratify = (y.nunique() > 1) and (y.value_counts().min() >= 2)
    if can_stratify:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        # If the split still degenerates (rare), fall back
        if ytr.nunique() < 2:
            Xtr, ytr = X, y
            Xte = X.iloc[0:0]
            yte = y.iloc[0:0]
    else:
        # tiny/imbalanced: just train on all data and skip eval
        Xtr, ytr = X, y
        Xte = X.iloc[0:0]
        yte = y.iloc[0:0]

    # ----- Train -----
    clf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
    )
    clf.fit(Xtr, ytr)

    # ----- Evaluate only if we have a proper 2-class model & non-empty test -----
    if len(Xte) > 0 and hasattr(clf, "predict_proba") and getattr(clf, "n_classes_", 2) == 2:
        prob = clf.predict_proba(Xte)[:, 1]
        pred = (prob >= 0.5).astype(int)
        print("Accuracy:", accuracy_score(yte, pred))
        try:
            print("ROC-AUC:", roc_auc_score(yte, prob))
        except Exception:
            pass
    else:
        print("Skipped evaluation (degenerate split or single-class train set).")

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "features": FEATURES}, MODELS / "rf_baseline.joblib")
    print("Saved model →", MODELS / "rf_baseline.joblib")
    print("Using features:", FEATURES)
