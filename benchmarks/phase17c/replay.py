"""Replay published field trajectories with the pinned jqe native referee."""
import gzip
import json
import sys
from pathlib import Path

from jieqi.native import GameStatus, NativeRules, RefereeSession
from jieqi.records import RefereeRecord
from jieqi.setup import Setup

directory = Path(__file__).resolve().parent
rules = NativeRules(sys.argv[1])
games = plies = 0
official = len(sys.argv) == 3 and sys.argv[2] == "--official"
filename = "official-panel-games.jsonl.gz" if official else "field-games.jsonl.gz"
seeds = json.loads((directory / "evidence/official-seeds.json").read_text())
with gzip.open(directory / "evidence" / filename, "rt") as raw:
    for line in raw:
        game = json.loads(line)
        with RefereeSession(rules, RefereeRecord.start(Setup.from_seed(seeds[game["case"]] if official else game["seed"]))) as live:
            for move in game["moves"]:
                assert live.snapshot.status is GameStatus.ONGOING
                live.advance(move)
            assert live.snapshot.status.name == game["status"]
            assert rules.adjudicate_record(live.record) is live.snapshot.status
        games += 1
        plies += len(game["moves"])
assert games == (1024 if official else 384)
print(f"{games} games and {plies} plies verified")
