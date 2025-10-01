import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["y"] = (out["winner"] == "p1").astype(int)
    out["rank_diff"] = out["p2_rank"] - out["p1_rank"]
    out["rank_ratio"] = (out["p2_rank"] + 1) / (out["p1_rank"] + 1)
    out["fs_diff"] = out["p1_first_serve_pct"] - out["p2_first_serve_pct"]
    out["ace_diff"] = out["p1_aces"] - out["p2_aces"]
    out["df_diff"] = out["p1_double_faults"] - out["p2_double_faults"]
    out["winners_diff"] = out["p1_winners"] - out["p2_winners"]
    out["ue_diff"] = out["p2_ue"] - out["p1_ue"]
    out["p1_bp_rate"] = (
        (out["p1_bp_won"] / out["p1_bp_total"])
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )
    out["p2_bp_rate"] = (
        (out["p2_bp_won"] / out["p2_bp_total"])
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )
    out["bp_rate_diff"] = out["p1_bp_rate"] - out["p2_bp_rate"]
    out["age_diff"] = out["p1_age"] - out["p2_age"]
    out["hand_diff"] = out["p1_hand"] - out["p2_hand"]
    for s in [0, 1, 2]:
        out[f"surface_{s}"] = (out["surface"] == s).astype(int)
    return out.drop(columns=["winner"])
