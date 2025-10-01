from pathlib import Path
import pandas as pd
from dataclasses import dataclass
from utils import PROCESSED, save_df

@dataclass
class EloConfig:
    base_k: int = 32
    init_elo: int = 1500

def expected(r_a, r_b):
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))

def update(r_a, r_b, s_a, k):
    return r_a + k * (s_a - expected(r_a, r_b))

def build_player_aggregates(matches_path=PROCESSED / "train_features.csv",
                            out_path=PROCESSED / "player_aggregates.csv"):
    """Build per-player aggregates (age_mean, rank_mean, hand, elo_overall)."""
    df = pd.read_csv(matches_path).copy()

    # Ensure required columns exist (defaults for missing)
    for col, default in {
        "p1": "P1", "p2": "P2",
        "p1_age": 25, "p2_age": 25,
        "p1_rank": 100, "p2_rank": 100,
        "p1_hand": 0, "p2_hand": 0,
        "date": "1970-01-01",
        "y": 1,
    }.items():
        if col not in df.columns:
            df[col] = default

    # Aggregate simple stats
    players = pd.DataFrame(sorted(set(df["p1"]).union(set(df["p2"]))), columns=["player"])
    p1_stats = df.groupby("p1")[["p1_age", "p1_rank", "p1_hand"]].mean(numeric_only=True).rename(
        columns={"p1_age": "age_mean", "p1_rank": "rank_mean"}
    )
    p2_stats = df.groupby("p2")[["p2_age", "p2_rank", "p2_hand"]].mean(numeric_only=True).rename(
        columns={"p2_age": "age_mean", "p2_rank": "rank_mean"}
    )

    players = players.set_index("player")
    players["age_mean"] = None
    players["rank_mean"] = None
    players["hand"] = 0

    players.loc[p1_stats.index, ["age_mean", "rank_mean"]] = p1_stats[["age_mean", "rank_mean"]]
    players.loc[p2_stats.index, ["age_mean", "rank_mean"]] = players.loc[p2_stats.index, ["age_mean", "rank_mean"]].fillna(
        p2_stats[["age_mean", "rank_mean"]]
    )

    # Handedness from whichever side provides it first
    for name, h in df[["p1", "p1_hand"]].drop_duplicates().values:
        players.loc[name, "hand"] = int(h)
    for name, h in df[["p2", "p2_hand"]].drop_duplicates().values:
        if pd.isna(players.loc[name, "hand"]) or players.loc[name, "hand"] == 0:
            players.loc[name, "hand"] = int(h)

    # ELO over time
    cfg = EloConfig()
    elo = {p: cfg.init_elo for p in players.index}
    df_sorted = df.sort_values("date")
    for _, r in df_sorted.iterrows():
        a, b = r["p1"], r["p2"]
        s_a = 1.0 if int(r.get("y", 1)) == 1 else 0.0
        new_a = update(elo[a], elo[b], s_a, cfg.base_k)
        new_b = update(elo[b], elo[a], 1.0 - s_a, cfg.base_k)
        elo[a], elo[b] = new_a, new_b

    players["elo_overall"] = players.index.map(lambda p: elo[p])
    players = players.reset_index()

    save_df(players, out_path)
    print("Wrote", out_path, "rows=", len(players))

if __name__ == "__main__":
    build_player_aggregates()
