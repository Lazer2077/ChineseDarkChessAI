"""Compute paired score and equivalent Elo differences for the recorded field."""
import collections
import gzip
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("Stock-A", "SymResNet-4x32")


def elo(score):
    return 400 * math.log10(score / (1 - score))


def summarize():
    plan = json.loads((HERE / "evidence/field-plan.json").read_text())
    grid = {}
    with gzip.open(HERE / "evidence/field-games.jsonl.gz", "rt") as games:
        for line in games:
            game = json.loads(line)
            index, seat = game["layout"], game["seat"]
            assert plan["seeds"][index] == game["seed"]
            key = (index, seat, game["opponent"], game["arm"])
            assert key not in grid and game["moves"]
            red_score = {"BLACK_LOSES": 1, "RED_LOSES": 0, "DRAW": 0.5}[game["status"]]
            grid[key] = red_score if seat == 0 else 1 - red_score
    opponents = list(plan["opponents"])
    n = len(plan["seeds"])
    assert len(grid) == plan["games"] == n * 2 * len(opponents) * len(ARMS)
    rows = {}
    for opponent in opponents:
        rows[opponent] = {}
        for arm in ARMS:
            scores = [grid[i, s, opponent, arm] for i in range(n) for s in (0, 1)]
            rows[opponent][arm] = [scores.count(v) for v in (1, 0.5, 0)]
    # Equal opponent weights. The sampling unit includes all games on one layout.
    means = [[sum(grid[i, s, o, arm] for s in (0, 1) for o in opponents)
              / (2 * len(opponents)) for arm in ARMS] for i in range(n)]
    def effect(indices):
        a, b = [sum(means[i][j] for i in indices) / n for j in range(2)]
        return b-a, elo(b)-elo(a)
    rng = random.Random(20261203)
    delta, equivalent = effect(range(n))
    boot = sorted(effect(rng.choices(range(n), k=n))[1] for _ in range(10000))
    return dict(wdl=rows, score_delta=delta, equivalent_elo_delta=equivalent,
                paired_95=[boot[249], boot[9749]], layouts=n)


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
