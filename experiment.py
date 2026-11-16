"""Which of the opponent / circumstance features actually help?

    python experiment.py          # last 3 seasons, walk-forward
    python experiment.py 4        # last 4 seasons

For each position the model is trained on all seasons before S and scored on S, for each of the most recent
seasons, with (a) the old features only, (b) the old features plus ONE matchup group, (c) plus all of them.
Lower MAE and higher weekly rank correlation are better. Keep a group only if it helps most positions
across folds; set its flag to False in matchups.ENABLE otherwise.
"""
import sys

import pandas as pd

from matchups import GROUPS
from outliers import prepare
from train import MODEL_POSITIONS, walk_forward


def main(folds=3):
    stats = pd.read_parquet("data/player_stats.parquet")
    sched = pd.read_parquet("data/schedules.parquet")
    df, feats, _ = prepare(stats, sched)
    matchup = [f for fs in GROUPS.values() for f in fs]
    base = [f for f in feats if f not in matchup]
    for pos in MODEL_POSITIONS:
        print(f"\n{pos}  (walk-forward over the last {folds} seasons)")
        runs = [("old features only", base)]
        runs += [(f"+ {g}", base + [f for f in fs if f in df.columns]) for g, fs in GROUPS.items()]
        runs += [("+ all matchup groups", base + [f for f in matchup if f in df.columns])]
        ref = None
        for name, fs in runs:
            mae, rank = walk_forward(df, fs, pos, folds)
            if ref is None:
                ref = (mae, rank)
            print(f"  {name:24s} MAE {mae:.3f} ({mae - ref[0]:+.3f})  rank {rank:.3f} ({rank - ref[1]:+.3f})")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)