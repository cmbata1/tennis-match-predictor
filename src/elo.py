from dataclasses import dataclass
import math


@dataclass
class EloConfig:
    base_k: int = 32
    surface_bonus: float = 0.05
    init_elo: int = 1500


def expected_score(r_a, r_b):
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))


def update_elo(r_a, r_b, score_a, k):
    exp_a = expected_score(r_a, r_b)
    return r_a + k * (score_a - exp_a)


def run_match_elo(r_a, r_b, winner_is_a: bool, k_a: float, k_b: float):
    s_a = 1.0 if winner_is_a else 0.0
    s_b = 1.0 - s_a
    new_a = update_elo(r_a, r_b, s_a, k_a)
    new_b = update_elo(r_b, r_a, s_b, k_b)
    return new_a, new_b
