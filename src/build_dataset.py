from pathlib import Path
import pandas as pd
from utils import load_raw, save_df, PROCESSED
from features import engineer_features

RAW_FILE = "wta_2023_2025_mapped.csv"   # <- use your real CSV name in data/raw

# Columns we need to swap when mirroring a match
SWAP_PAIRS = [
    ("p1", "p2"),
    ("p1_rank", "p2_rank"),
    ("p1_hand", "p2_hand"),
    ("p1_age", "p2_age"),
    ("p1_first_serve_pct", "p2_first_serve_pct"),
    ("p1_aces", "p2_aces"),
    ("p1_double_faults", "p2_double_faults"),
    ("p1_winners", "p2_winners"),
    ("p1_ue", "p2_ue"),
    ("p1_bp_won", "p2_bp_won"),
    ("p1_bp_total", "p2_bp_total"),
    # surface, best_of, round, tournament, date stay the same
]

def mirror_matches(df: pd.DataFrame) -> pd.DataFrame:
    mirrored = df.copy()
    # swap all paired columns
    for a, b in SWAP_PAIRS:
        if a in mirrored.columns and b in mirrored.columns:
            tmp = mirrored[a].copy()
            mirrored[a] = mirrored[b]
            mirrored[b] = tmp
    # flip winner tag: if original says 'p1', mirrored becomes 'p2' (and vice versa)
    if "winner" in mirrored.columns:
        mirrored["winner"] = mirrored["winner"].map({"p1": "p2", "p2": "p1"}).fillna("p2")
    return mirrored

if __name__ == "__main__":
    # 1) Load your real raw CSV
    df = load_raw(RAW_FILE)

    # 2) If labels are all one class (e.g., winner='p1' for every row), augment by mirroring
    only_one_label = ("winner" in df.columns) and (df["winner"].nunique() == 1)
    if only_one_label:
        df_balanced = pd.concat([df, mirror_matches(df)], ignore_index=True)
    else:
        df_balanced = df

    # 3) Engineer features (this computes y from the winner column)
    feats = engineer_features(df_balanced)

    # 4) Save
    out_path = PROCESSED / "train_features.csv"
    save_df(feats, out_path)
    print("Wrote", out_path, "rows=", len(feats))
