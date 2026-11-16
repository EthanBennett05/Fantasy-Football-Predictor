"""Learn from the backtest log: where is the model systematically wrong, and is it fixable?

Works on the rows in data/backtest_log.parquet (see backtest.py). "error" everywhere below is
actual - projected, so a POSITIVE number means the model under-projected.

Three questions, each answered with an out-of-sample check so a pattern that only exists in a few weeks
of noise does not look like a discovery:

  1. slice_bias         Are there kinds of games (road, wind, backups promoted, big favorites, ...) where the model
                        misses in the same direction again and again?
  2. bias_correction    Would simply shifting each position's projection by its past average miss have helped?
  3. residual_probe     Can a small model predict the miss from the features? If it can (walk-forward, on weeks it has
                        never seen), the main model is leaving signal on the table and the importance list says where.

The honest default answer to 2 and 3 is "no": the main model is already retrained on every played game, so
leftover structure is usually small. Treat a result as real only if it persists as more weeks are added.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

ALL_POS = ["QB", "RB", "WR", "TE", "K", "DST"]
MIN_N = 25

# name -> (column, bins or None for use-as-is)
SLICES = {
    "home (1) / away (0)": ("is_home", None),
    "dome / closed roof": ("is_dome", None),
    "usage slot on team": ("slot", None),
    "elevated role": ("elevated_role", None),
    "injury status": ("injury_status", None),
    "defense tier faced": ("def_tier", None),
    "depth chart": ("depth", None),
    "Vegas implied team points": ("implied_total", [0, 17, 20, 23, 26, 60]),
    "Vegas expected margin": ("exp_margin", [-30, -7, -3, 3, 7, 30]),
    "game total": ("total_line", [0, 40, 44, 48, 52, 70]),
    "wind mph": ("wind", [-1, 5, 10, 15, 40]),
    "temperature": ("temp", [-20, 40, 55, 70, 120]),
    "snap share (last 3)": ("offense_pct_roll3", [-0.01, 0.25, 0.5, 0.75, 1.01]),
    "games of history": ("games_played", [-1, 3, 8, 16, 1000]),
    "weeks since last game": ("weeks_since", [0, 1, 2, 3, 11]),
    "targets vacated at position": ("vac_targets_pos", [-1, 0, 4, 8, 100]),
    "carries vacated at position": ("vac_carries_pos", [-1, 0, 4, 8, 100]),
    "projection size": ("predicted_pts", [0, 5, 8, 12, 16, 20, 60]),
    "boom chance": ("p_boom", [0, 0.03, 0.06, 0.1, 1]),
    "bust chance": ("p_bust", [0, 0.03, 0.06, 0.1, 1]),
}

PROBE = dict(n_estimators=60, learning_rate=0.05, num_leaves=4, min_child_samples=40, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0, verbose=-1)


def scored(res):
    """Rows that have both a projection and a real result, with the miss and a week key attached."""
    r = res[res.actual_pts.notna() & (res.predicted_pts > 0)].copy().reset_index(drop=True)
    r["error"] = r.actual_pts - r.predicted_pts
    r["key"] = r.bt_season * 100 + r.bt_week
    return r


# ---------------------------------------------------------------- 1. where is it biased?

def slice_bias(r, min_n=MIN_N, min_t=2.5):
    """One row per (slice, position, cell). 'weeks agree' is the share of backtest weeks whose average miss in
    that cell has the same sign as the overall miss; flag = clearly nonzero AND consistent AND seen in 3+ weeks."""
    rows = []
    groups = [("ALL", r)] + [(p, g) for p, g in r.groupby("position")]
    for name, (c, bins) in SLICES.items():
        if c not in r.columns:
            continue
        for pos, g in groups:
            x = g[c]
            if bins is not None:
                x = pd.cut(pd.to_numeric(x, errors="coerce"), bins)
            for cell, h in g.groupby(x, observed=True):
                n = len(h)
                if n < min_n or n == len(g):  # a cell holding everyone says nothing
                    continue
                sd = h.error.std()
                if not sd or np.isnan(sd):
                    continue
                bias = h.error.mean()
                wk = h.groupby("key").error.mean()
                rows.append({
                    "slice": name, "position": pos, "cell": str(cell), "n": n, "weeks": len(wk),
                    "avg miss": round(float(bias), 2), "MAE": round(float(h.error.abs().mean()), 2),
                    "t": round(float(bias / (sd / np.sqrt(n))), 1),
                    "weeks agree": round(float((np.sign(wk) == np.sign(bias)).mean()), 2),
                })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["flag"] = (out.t.abs() >= min_t) & (out["weeks agree"] >= 0.6) & (out.weeks >= 3)
    return out.reindex(out.t.abs().sort_values(ascending=False).index).reset_index(drop=True)


# ---------------------------------------------------------------- 2. would a bias shift have helped?

def bias_correction_test(r, min_weeks=3):
    """For each week, shift every projection by the position's average miss over EARLIER weeks only."""
    keys = sorted(r.key.unique())
    rows = []
    for pos in ALL_POS:
        v = r[r.position == pos]
        before, after = [], []
        for i in range(min_weeks, len(keys)):
            past, now = v[v.key.isin(keys[:i])], v[v.key == keys[i]]
            if past.empty or now.empty:
                continue
            shift = past.error.mean()
            before.append(now.error.abs())
            after.append((now.error - shift).abs())
        if before:
            b, a = pd.concat(before), pd.concat(after)
            rows.append({"position": pos, "players tested": len(b), "avg miss so far": round(float(v.error.mean()), 2),
                         "MAE now": round(float(b.mean()), 3), "MAE with shift": round(float(a.mean()), 3),
                         "change": round(float(a.mean() - b.mean()), 3)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. can the miss be predicted?

def _feature_cols(r):
    skip_exact = {"error", "key", "z", "resid", "boom", "bust", "boom_minus_bust", "played", "injury_exit",
                  "actual_vs_proj", "season", "week", "predicted_pts_raw"}
    skip_prefix = ("actual", "c_", "bt_", "floor", "ceiling", "p_")
    cols = []
    for c in r.select_dtypes(include=["number", "bool"]).columns:
        if c in skip_exact or c.startswith(skip_prefix):
            continue
        if r[c].notna().sum() < 50 or r[c].nunique(dropna=True) < 2:
            continue
        cols.append(c)
    return cols


def residual_probe(r, min_weeks=6, shrink=0.5):
    """Walk-forward: for each week, fit a small model of the miss on all EARLIER weeks, predict the miss for this
    week, and apply half of it. Returns (per-position comparison, top features of a model fit on every week)."""
    keys = sorted(r.key.unique())
    if len(keys) < min_weeks:
        return pd.DataFrame(), pd.DataFrame()
    r = r.copy()
    r["pos_code"] = r.position.map({p: i for i, p in enumerate(ALL_POS)})
    cols = _feature_cols(r) + ["pos_code"]
    r[cols] = r[cols].astype(float)
    pred = pd.Series(np.nan, index=r.index)
    for i in range(4, len(keys)):
        tr, te = r[r.key.isin(keys[:i])], r[r.key == keys[i]]
        m = lgb.LGBMRegressor(**PROBE).fit(tr[cols], tr.error)
        pred.loc[te.index] = m.predict(te[cols])
    ok = pred.notna()
    v = r[ok].assign(fix=pred[ok])
    rows = []
    for pos in ALL_POS + ["ALL"]:
        g = v if pos == "ALL" else v[v.position == pos]
        if g.empty:
            continue
        now, after = g.error.abs().mean(), (g.error - shrink * g.fix).abs().mean()
        rows.append({"position": pos, "players tested": len(g), "MAE now": round(float(now), 3),
                     "MAE with correction": round(float(after), 3), "change": round(float(after - now), 3)})
    final = lgb.LGBMRegressor(**PROBE).fit(r[cols], r.error)
    gain = pd.Series(final.booster_.feature_importance("gain"), index=cols)
    imp = (gain / gain.sum()).sort_values(ascending=False).head(10).round(3)
    return pd.DataFrame(rows), imp.rename("share of gain").reset_index().rename(columns={"index": "feature"})


# ---------------------------------------------------------------- entry point

def diagnostic_sections(res):
    """[(title, DataFrame)] for the CLI report and the app."""
    r = scored(res)
    if r.empty:
        return []
    sb = slice_bias(r)
    flagged = sb[sb.flag].head(20) if not sb.empty else sb
    out = [("Where the model misses the same way again and again (flagged cells; avg miss = actual - projected)", flagged)]
    out.append(("Would shifting each position by its past average miss have helped? (walk-forward)", bias_correction_test(r)))
    cmp_, imp = residual_probe(r)
    out.append(("Can a small model predict the miss? (walk-forward; negative change = improvement)", cmp_))
    out.append(("Features that probe leaned on most (only meaningful if the line above improves)", imp))
    return out