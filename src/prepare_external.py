import pandas as pd
from pathlib import Path
import json
from utils import RAW, PROCESSED, save_df

SURF_MAP = {"hard": 0, "clay": 1, "grass": 2}


def normalize_date(s):
    s = str(s)
    if len(s) == 8 and s.isdigit():
        return f"{s[0:4]}-{s[4:6]}-{s[6:8]}"
    return s


def prepare_external(
    csv_path: str, mapping_json: str, out_path=RAW / "external_mapped.csv"
):
    cfg = json.loads(Path(mapping_json).read_text())
    df = pd.read_csv(csv_path)

    def map_col(target, default=None):
        src = cfg.get(target, None)
        if src is None:
            return default
        return df[src] if src in df.columns else default

    out = pd.DataFrame()
    out["tournament"] = df.get("tournament", "Unknown")
    out["date"] = map_col("date", df.get("date", "")).map(normalize_date)
    out["surface"] = (
        df[cfg["surface"]]
        .fillna("Hard")
        .astype(str)
        .str.lower()
        .map(SURF_MAP)
        .fillna(0)
        .astype(int)
    )
    out["p1"] = map_col("p1", "Player A")
    out["p2"] = map_col("p2", "Player B")
    out["p1_rank"] = map_col("p1_rank", 100)
    out["p2_rank"] = map_col("p2_rank", 100)
    out["p1_hand"] = map_col("p1_hand", 0)
    out["p2_hand"] = map_col("p2_hand", 0)
    out["p1_age"] = df.get("p1_age", 25)
    out["p2_age"] = df.get("p2_age", 25)
    out["best_of"] = map_col("best_of", 3)
    out["round"] = map_col("round", "R32")
    stats = cfg.get("stats", {})
    for k, src in stats.items():
        if src and src in df.columns:
            out[k] = df[src]
        else:
            out[k] = 0
    out["winner"] = "p1"
    save_df(out, Path(out_path))
    print("Mapped", len(out), "rows →", out_path)
    return out


if __name__ == "__main__":
    pass
