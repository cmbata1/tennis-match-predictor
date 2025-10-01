from src.features import engineer_features
import pandas as pd


def test_engineer_features_smoke():
    df = pd.DataFrame(
        [
            {
                "p1_rank": 1,
                "p2_rank": 2,
                "p1_first_serve_pct": 0.6,
                "p2_first_serve_pct": 0.5,
                "p1_aces": 5,
                "p2_aces": 3,
                "p1_double_faults": 1,
                "p2_double_faults": 2,
                "p1_winners": 20,
                "p2_winners": 15,
                "p1_ue": 10,
                "p2_ue": 12,
                "p1_bp_won": 2,
                "p1_bp_total": 5,
                "p2_bp_won": 1,
                "p2_bp_total": 4,
                "p1_age": 25,
                "p2_age": 27,
                "p1_hand": 0,
                "p2_hand": 1,
                "surface": 0,
                "winner": "p1",
            }
        ]
    )
    out = engineer_features(df)
    assert "rank_diff" in out.columns and "bp_rate_diff" in out.columns
    assert "y" in out.columns
