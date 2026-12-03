"""Repeat a field game. Supply the same pinned opponent binaries and networks."""
import argparse
from contextlib import closing
import hashlib
import importlib.util
import json
from pathlib import Path

from jieqi.native import GameStatus, NativeRules, RefereeSession
from jieqi.records import RefereeRecord
from jieqi.setup import Setup

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("jqe_checkout", type=Path)
parser.add_argument("library", type=Path)
parser.add_argument("stock_net", type=Path)
parser.add_argument("opponent", choices=["AB-v0.2d", "jqe-it014", "Pika-wasm-native"])
parser.add_argument("executable", type=Path)
parser.add_argument("layout", type=int, choices=range(32))
parser.add_argument("seat", type=int, choices=(0, 1))
parser.add_argument("--opponent-net", type=Path)
parser.add_argument("--stock", action="store_true")
args = parser.parse_args()
plan = json.loads((HERE / "evidence/field-plan.json").read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
expected = plan["profiles"][args.opponent]
assert digest(args.executable) == expected[0]
assert (digest(args.opponent_net) if args.opponent_net else None) == expected[1]
assert digest(args.stock_net) == "fdb6245b868bb204cf2b64fc4f8440d7a1e22b73abdd2a13dce180b65b01619e"
spec = importlib.util.spec_from_file_location("match", args.jqe_checkout / "engine/tools/match.py")
match = importlib.util.module_from_spec(spec)
spec.loader.exec_module(match)
options = {"Threads": 1, "Hash": 16, "EvalFile": str(args.stock_net.resolve())}
if not args.stock:
    options.update(DualMode=13, SymA256MinDepth=2, SymNetMinDepth=5, SymNetMaxDark=12,
                   SymNetMaxMisses=12, SymNetPath=str(HERE / "weights/SymResNet-4x32.fp32"))
opp_opts = {"Threads": 1, "Hash": 16}
if args.opponent_net:
    opp_opts["EvalFile"] = str(args.opponent_net.resolve())
home_command = ["env", "-u", "ABJ_TIER", "-u", "JQE_TIER", "-u", "ABJ_NO_FASTHEAD",
                "-u", "ABJ_B128_NET", "ABJ_B128_PROFILE=off", "ABJ_EXACT_NODES=1",
                str(HERE / "engine/abjchess-x86-64-bmi2")]
rule = NativeRules(args.library.resolve())
seed = plan["seeds"][args.layout]
with closing(match.Engine("home", home_command, options=options, pad=False)) as home, \
     closing(match.Engine("other", [str(args.executable.resolve())], options=opp_opts,
                          pad=plan["opponents"][args.opponent][2])) as other, \
     RefereeSession(rule, RefereeRecord.start(Setup.from_seed(seed))) as game:
    home.new_game()
    other.new_game()
    moves = []
    while game.snapshot.status is GameStatus.ONGOING:
        player = home if len(moves) % 2 == args.seat else other
        observed = game.record.observe(game.record.turn)
        events = [(e.protocol_token(), e.revealed_mover is not None) for e in observed.history]
        move, _ = player.go(events, "nodes 96000", 60)
        game.advance(move)
        moves.append(move)
    assert rule.adjudicate_record(game.record) is game.snapshot.status
    print(json.dumps(dict(seed=seed, moves=moves, status=game.snapshot.status.name)))
