# Phase 17C fixed-work engine and match records

Read [the evaluation report](REPORT.md) for the candidate, controls, field and uncertainty. The engine derives from AB-JChess-20261031 (source revision efc83867230a26bbcd4a6c4cf644b69e154b452e). Upstream attribution and GPLv3 license texts are in `engine/`. Phase 17C adds a symmetric evaluation path and an optional spatial residual evaluated during the original search.

## Running the measured candidate

The supplied Linux x86-64 executable requires BMI2, AVX2 and FMA. Download the official `abjchess-20261030.nnue` from the [AB-JChess release](https://github.com/lxsgx23/AB-JChess/releases/tag/AB-JChess-20261031). Its SHA-256 is `fdb6245b868bb204cf2b64fc4f8440d7a1e22b73abdd2a13dce180b65b01619e`. From this directory, launch the recorded fixed-node profile:

```sh
ABJ_EXACT_NODES=1 ABJ_B128_PROFILE=off ./engine/abjchess-x86-64-bmi2
```

Send the following UCI commands, substituting the two absolute network paths:

```text
uci
setoption name Threads value 1
setoption name Hash value 16
setoption name EvalFile value /absolute/path/to/abjchess-20261030.nnue
setoption name DualMode value 13
setoption name SymA256MinDepth value 2
setoption name SymNetMinDepth value 5
setoption name SymNetMaxDark value 12
setoption name SymNetMaxMisses value 12
setoption name SymNetPath value /absolute/path/to/weights/SymResNet-4x32.fp32
isready
ucinewgame
position startpos
go nodes 96000
```

The released-search control uses the same executable and EvalFile with DualMode 0. For an unprofiled rebuild of the source on Linux, use a fresh output directory: `bash engine/src/isa/build_tier.sh x86-64-bmi2 ./out`. Timing figures in the report apply to the supplied measured binary.

## Checking the evidence

Run `python3 analyze.py` for the equal-weight field comparison and paired layout bootstrap. Field game records contain seed, opponent, engine arm, candidate seat (0 = red), move list and native terminal status. Field-plan records the opponent executable/weight digests and layout assignment. The official panel uses its own layout book, supplied as the ordered seed list in evidence/.

To independently replay the field, build the native rules library from [the pinned jqe repository](https://github.com/devinokeefe/jieqi/tree/331a6e612a038c4a04cf980f7b9482910fd50078), then run:

```sh
PYTHONPATH=/path/to/jieqi python3 replay.py /absolute/path/to/libjieqi_rules.so
```

With the same pinned binaries, `play_one.py` reruns a chosen layout, seat and opponent. Its `--stock` switch selects the control. Use `python3 play_one.py --help` with the referee checkout on PYTHONPATH. Pin the invoking process to one physical core, for example with taskset. Field seeds are development data after publication.

For the opponent-adjusted sensitivity analysis run `python3 rating.py` with NumPy installed. Pass `--official` after the native library path to replay the earlier 1,024-game official panel.
