"""Tune the regression models so they predict better, without fooling yourself.

    python tune.py

For each position:
  1. REGULARIZATION  tries a small grid of tree sizes / minimum leaf sizes / tree counts.
  2. PRUNING         drops feature groups (vacated, red zone, weather, matchup groups, ...) one at a time,
                     but only when removing a group clearly lowers error without hurting ranking.
  3. SEED AVERAGING  the final model is the average of several models with different random seeds.

Steps 1 and 2 are judged by walk-forward validation on the three seasons BEFORE the newest one. The newest
season (the current, partial one) is held out and used once at the end to confirm the tuned setup really beats
the old defaults. A position's tuned settings are saved only if they pass that check; otherwise it keeps the
defaults. Results go to tuned.json, which train.py reads automatically.

Takes a while (many model fits): expect roughly 10-30 minutes.
"""
import json
import time
from pathlib import Path

import pandas as pd

import train as T
from outliers import prepare
from train import MODEL_POSITIONS, TARGET, feature_groups, walk_forward

GRID = [dict(num_leaves=l, min_child_samples=m) for l in (7, 15) for m in (50, 150, 300)]
TREES = (200, 400)           # at learning_rate 0.03
PRUNE_MIN_MAE = 0.01         # a group is dropped only if removing it lowers MAE by at least this much...
PRUNE_MAX_RANK_DROP = 0.005  # ...and weekly rank correlation does not fall by more than this
MAX_DROPS = 4
SEEDS = 5


def _fmt(m):
    return f"MAE {m[0]:.3f} rank {m[1]:.3f}"


def tune_position(df, feats, pos):
    """Returns the tuned config for one position, or None if it did not beat the old defaults on the held-out season."""
    d = df[df.position == pos].dropna(subset=["pts_roll3", T.TARGET])
    seasons = sorted(d.season.unique())
    if len(seasons) < 5:
        print(f"{pos}: not enough seasons to tune safely, keeping defaults")
        return None
    tune_s, confirm_s = seasons[-4:-1], seasons[-1:]

    def wf(fs, params=None, n=300, seeds=1, ss=tune_s):
        return walk_forward(df, fs, pos, n_estimators=n, params=params, seeds=seeds, seasons=ss)

    print(f"\n===== {pos}: tuning on seasons {tune_s[0]}-{tune_s[-1]}, confirming on {confirm_s[0]} =====")
    base = wf(feats)
    print(f"  defaults (15 leaves, min leaf 50, 300 trees): {_fmt(base)}")

    # 1. regularization
    best_params, best_n, best = {}, 300, base
    for params in GRID:
        for n in TREES:
            m = wf(feats, params, n)
            print(f"  leaves {params['num_leaves']:>2} min_leaf {params['min_child_samples']:>3} trees {n}: {_fmt(m)}")
            if m[0] < best[0]:
                best_params, best_n, best = params, n, m
    print(f"  -> best settings: {best_params or 'defaults'}, {best_n} trees: {_fmt(best)}")

    # 2. prune feature groups (greedy, one at a time)
    keep, cur, dropped = list(feats), best, []
    groups = feature_groups(feats)
    for _ in range(MAX_DROPS):
        cands = []
        for name, fs in groups.items():
            if name in dropped:
                continue
            sub = [f for f in keep if f not in fs]
            if len(sub) == len(keep):
                continue
            m = wf(sub, best_params, best_n)
            if cur[0] - m[0] >= PRUNE_MIN_MAE and m[1] >= cur[1] - PRUNE_MAX_RANK_DROP:
                cands.append((m[0], name, sub, m))
        if not cands:
            break
        _, name, keep, cur = min(cands, key=lambda c: c[0])
        dropped.append(name)
        print(f"  dropped group '{name}': {_fmt(cur)}")
    if not dropped:
        print("  no feature group was worth dropping")

    # 3. confirm on the held-out newest season: old defaults vs tuned + seed-averaged
    old = wf(feats, None, 300, 1, confirm_s)
    new = wf(keep, best_params, best_n, SEEDS, confirm_s)
    print(f"  HELD-OUT {confirm_s[0]}: old defaults {_fmt(old)} | tuned {SEEDS}-seed {_fmt(new)} "
          f"(MAE {new[0] - old[0]:+.3f}, rank {new[1] - old[1]:+.3f})")
    if new[0] <= old[0]:
        print("  -> tuned settings saved")
        return {
            "params": best_params, "n_estimators": best_n, "seeds": SEEDS,
            "drop": [f for f in feats if f not in set(keep)],
            "dropped_groups": dropped,
            "tune_mae": round(cur[0], 4), "heldout_mae_old": round(old[0], 4), "heldout_mae_new": round(new[0], 4),
        }
    print("  -> did not beat the old defaults on the held-out season, keeping defaults")
    return None


def main():
    t0 = time.time()
    stats = pd.read_parquet("data/player_stats.parquet")
    sched = pd.read_parquet("data/schedules.parquet")
    df, feats, _ = prepare(stats, sched)
    tuned = {}
    for pos in MODEL_POSITIONS:
        cfg = tune_position(df, feats, pos)
        if cfg:
            tuned[pos] = cfg
    T.TUNED_PATH.write_text(json.dumps(tuned, indent=2))
    # force a retrain with the new settings on the next predict / train run
    for d in ("models", "models_backtest"):
        meta = Path(d) / "meta.json"
        if meta.exists():
            meta.unlink()
    print(f"\nSaved {T.TUNED_PATH} for: {', '.join(tuned) or 'no positions (defaults kept)'}  "
          f"({(time.time() - t0) / 60:.1f} min)")
    print("Run `python outliers.py` (or just predict.py) to retrain with these settings.")


if __name__ == "__main__":
    main()