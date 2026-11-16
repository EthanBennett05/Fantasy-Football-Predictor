"""Boom / bust probabilities.

boom: a game far ABOVE the player's own recent baseline (e.g. a 12-pt player scores 35)
bust: a game far BELOW it, excluding games the player left early with an injury

Also produces a per-player points RANGE: floor_pts / ceiling_pts are the 15th and 85th percentile of the
player's projected score, from quantile regression models (so a volatile player gets a wider range than a
steady one). boom_minus_bust is a quick skew indicator (positive = more upside than downside). It is NOT
added to the projection, because predicted_pts is already a mean that has booms and busts averaged in.

Run `python outliers.py` for training, `python outliers.py report` for the evidence tables.
"""
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

import train as T
from train import KEY, MODEL_POSITIONS, TARGET, build_features, team_games, train_models

MIN_BASE, SD_FLOOR = 8.0, 4.0  # only label players averaging 8+ pts; floor on the std so tiny stds don't explode z
KINDS = ["boom", "bust"]
EXTRA = ["pts_std8", "pts_max8", "boom_rate_prior", "bust_rate_prior", "team_qb_roll3", "opp_pct"]

CLF_PARAMS = dict(
    n_estimators=300, learning_rate=0.02, num_leaves=7, min_child_samples=60,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1,
)

# Range models: quantile regression of the player's score. name -> quantile.
RANGE_Q = {"floor": 0.15, "ceiling": 0.85}
RANGE_PARAMS = dict(
    n_estimators=250, learning_rate=0.03, num_leaves=7, min_child_samples=60,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1,
)


def _range_path(pos, name):
    return T.model_path(f"{pos}_{name}")


# ---------------------------------------------------------------- features and labels

def add_team_qb_form(df, sched):
    """Fantasy points of the QB who started each team game, rolled over the previous 3 games."""
    key = ["team", "season", "week"]
    qb = (
        df[(df.position == "QB") & df[TARGET].notna()]
        .sort_values("attempts").groupby(key).tail(1)[key + [TARGET]]
        .rename(columns={TARGET: "qb_pts"})
    )
    # start from the schedule so the upcoming week exists as a (NaN) row
    tg = team_games(sched)[key].drop_duplicates().merge(qb, on=key, how="left")
    tg = tg.sort_values(["team", "season", "week"])
    tg["team_qb_roll3"] = tg.groupby("team")["qb_pts"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    return df.merge(tg[key + ["team_qb_roll3"]], on=key, how="left")


def add_outlier_labels(df):
    df = df.sort_values(KEY).copy()
    g = df.groupby("player_id")[TARGET]
    df["pts_std8"] = g.transform(lambda s: s.shift(1).rolling(8, min_periods=4).std())
    df["pts_max8"] = g.transform(lambda s: s.shift(1).rolling(8, min_periods=4).max())

    base, sd = df["pts_roll8"], df["pts_std8"].clip(lower=SD_FLOOR)
    df["z"] = (df[TARGET] - base) / sd
    elig = base >= MIN_BASE
    df["boom"] = (elig & (df.z >= 2) & (df[TARGET] - base >= 8)).astype(float)
    df["bust"] = (elig & (df.z <= -1.5) & (df[TARGET] <= 0.5 * base)).astype(float)
    unknown = df[TARGET].isna() | base.isna() | df.pts_std8.isna()
    df.loc[unknown, ["boom", "bust"]] = np.nan

    # Left the game early (snap share far below normal): an injury, not a true bad game
    if "offense_pct" in df.columns and "offense_pct_roll3" in df.columns:
        df["injury_exit"] = ((df.offense_pct < 0.5 * df.offense_pct_roll3) & (df.offense_pct_roll3 > 0)).fillna(False)
    else:
        df["injury_exit"] = False
    df.loc[df.injury_exit, "bust"] = np.nan

    for k in KINDS:
        df[f"{k}_rate_prior"] = df.groupby("player_id")[k].transform(
            lambda s: s.shift(1).expanding(min_periods=4).mean()
        )
    # 1.0 = most generous defense to this position that week, 0 = toughest
    df["opp_pct"] = df.groupby(["season", "week", "position"])["opp_pos_allowed"].rank(pct=True)
    return df


def prepare(stats, sched):
    df, feats = build_features(stats, sched)
    df = add_team_qb_form(df, sched)
    df = add_outlier_labels(df)
    return df, feats, feats + EXTRA


# ---------------------------------------------------------------- boom / bust sizes (fallback range)

def outcome_sizes(df):
    """Per position: average points ABOVE the player's baseline in boom games and BELOW it in bust games.
    Only used as a fallback range if the quantile models are missing."""
    sizes = {}
    for pos in MODEL_POSITIONS:
        d = df[(df.position == pos) & (df.pts_roll8 >= MIN_BASE)]
        gain = (d[TARGET] - d.pts_roll8)[d.boom == 1].mean()
        loss = (d.pts_roll8 - d[TARGET])[d.bust == 1].mean()
        sizes[pos] = {
            "boom_gain": float(gain) if pd.notna(gain) else 0.0,
            "bust_loss": float(loss) if pd.notna(loss) else 0.0,
        }
    return sizes


# ---------------------------------------------------------------- training

def train_range_models(df, ofeats):
    """Quantile regressors for each position: the 15th and 85th percentile of the player's score.

    The printed 'below' rate is the share of last season's games that finished under the predicted quantile;
    it should land near the quantile itself (15% / 85%) if the range is calibrated."""
    for pos in MODEL_POSITIONS:
        d = df[df.position == pos].dropna(subset=["pts_roll3", TARGET])
        if d.empty:
            continue
        last = d.season.max() - 1
        tr, va = d[d.season < last], d[d.season == last]
        for name, alpha in RANGE_Q.items():
            if len(tr) and len(va):
                chk = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **RANGE_PARAMS).fit(tr[ofeats], tr[TARGET])
                below = float((va[TARGET].to_numpy() <= chk.predict(va[ofeats])).mean())
                print(f"{pos} {name} (q{alpha:.2f}): {below:.3f} of {last} games finished at or below it")
            final = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **RANGE_PARAMS).fit(d[ofeats], d[TARGET])
            joblib.dump(final, _range_path(pos, name))


def train_outlier_models(df, ofeats):
    T.MODEL_DIR.mkdir(exist_ok=True)
    for pos in MODEL_POSITIONS:
        d = df[(df.position == pos) & (df.pts_roll8 >= MIN_BASE) & df.pts_std8.notna()]
        if d.empty:
            continue
        last = d.season.max() - 1
        for kind in KINDS:
            dd = d[d[kind].notna()]
            tr, va = dd[dd.season < last], dd[dd.season == last]
            if dd[kind].nunique() < 2 or tr[kind].nunique() < 2:
                print(f"{pos} {kind}: not enough events, skipped")
                continue
            m = lgb.LGBMClassifier(**CLF_PARAMS).fit(tr[ofeats], tr[kind])
            if len(va) and va[kind].nunique() > 1:
                p = m.predict_proba(va[ofeats])[:, 1]
                top = va.assign(p=p).nlargest(max(1, len(va) // 10), "p")[kind].mean()
                brier_base = brier_score_loss(va[kind], np.full(len(va), tr[kind].mean()))
                print(
                    f"{pos} {kind}: base rate {va[kind].mean():.3f} | mean pred {p.mean():.3f} | "
                    f"AUC {roc_auc_score(va[kind], p):.3f} | Brier {brier_score_loss(va[kind], p):.4f} "
                    f"(constant {brier_base:.4f}) | top-decile hit rate {top:.3f}"
                )
            final = lgb.LGBMClassifier(**CLF_PARAMS).fit(dd[ofeats], dd[kind])
            joblib.dump(final, T.model_path(f"{pos}_{kind}"))
    train_range_models(df, ofeats)
    (T.MODEL_DIR / "outcome_sizes.json").write_text(json.dumps(outcome_sizes(df)))


def latest_played(df):
    p = df[df[TARGET].notna()].sort_values(["season", "week"])
    last = p.iloc[-1]
    return [int(last.season), int(last.week)]


def train_from_prepared(df, feats, ofeats):
    train_models(df, feats)
    train_outlier_models(df, ofeats)
    meta_path().write_text(json.dumps({
        "features": feats, "outlier_features": ofeats, "trained_through": latest_played(df),
    }))


def train_all(stats=None, sched=None):
    if stats is None:
        stats = pd.read_parquet("data/player_stats.parquet")
    if sched is None:
        sched = pd.read_parquet("data/schedules.parquet")
    df, feats, ofeats = prepare(stats, sched)
    train_from_prepared(df, feats, ofeats)
    return df, feats, ofeats


def meta_path():
    return T.MODEL_DIR / "meta.json"


def load_meta():
    return json.loads(meta_path().read_text()) if meta_path().exists() else {}


def models_current(feats, ofeats, trained_through):
    """True only if models exist, were built with these exact features, and include the latest played week."""
    meta = load_meta()
    if not all(T.model_path(p).exists() for p in MODEL_POSITIONS):
        return False
    if not (T.MODEL_DIR / "outcome_sizes.json").exists():
        return False
    if not all(_range_path(p, n).exists() for p in MODEL_POSITIONS for n in RANGE_Q):
        return False
    return (
        meta.get("features") == feats
        and meta.get("outlier_features") == ofeats
        and meta.get("trained_through") == trained_through
    )


# ---------------------------------------------------------------- scoring

def score_outliers(p, pos, ofeats, top=4):
    """Adds p_boom / p_bust, the top pre-game drivers of each (log-odds contributions), and the points range.

    p_boom / p_bust stay NaN for players whose baseline is under MIN_BASE points (models were not trained there).
    When p already has predicted_pts it also gets:
      floor_pts       15th percentile of the player's score (never above the projection, never below 0)
      ceiling_pts     85th percentile of the player's score (never below the projection)
      boom_minus_bust p_boom - p_bust, a skew indicator (NaN where there are no boom/bust odds)
    """
    p = p.copy()
    elig = ((p.pts_roll8 >= MIN_BASE) & p.pts_std8.notna()).to_numpy()
    for kind in KINDS:
        p[f"p_{kind}"] = np.nan
        drivers = [[] for _ in range(len(p))]
        path = T.model_path(f"{pos}_{kind}")
        if path.exists() and elig.any():
            m = joblib.load(path)
            X = p.loc[elig, ofeats]
            p.loc[elig, f"p_{kind}"] = m.predict_proba(X)[:, 1]
            contrib = m.predict(X, pred_contrib=True)[:, :-1]
            for row, i in enumerate(np.flatnonzero(elig)):
                order = np.argsort(-np.abs(contrib[row]))[:top]
                drivers[i] = [(ofeats[j], float(X.iloc[row, j]), round(float(contrib[row, j]), 2)) for j in order]
        p[f"{kind}_drivers"] = pd.Series(drivers, index=p.index, dtype=object)

    p["boom_minus_bust"] = p.p_boom - p.p_bust

    if "predicted_pts" in p.columns and len(p):
        lo_path, hi_path = _range_path(pos, "floor"), _range_path(pos, "ceiling")
        if lo_path.exists() and hi_path.exists():
            lo = joblib.load(lo_path).predict(p[ofeats])
            hi = joblib.load(hi_path).predict(p[ofeats])
            p["floor_pts"] = np.minimum(lo, p.predicted_pts.to_numpy()).clip(min=0)
            p["ceiling_pts"] = np.maximum(hi, p.predicted_pts.to_numpy())
        else:  # old position-wide fallback
            sizes_path = T.MODEL_DIR / "outcome_sizes.json"
            s = json.loads(sizes_path.read_text()).get(pos) if sizes_path.exists() else None
            if s:
                p["ceiling_pts"] = p.predicted_pts + s["boom_gain"]
                p["floor_pts"] = (p.predicted_pts - s["bust_loss"]).clip(lower=0)
                p.loc[~elig, ["ceiling_pts", "floor_pts"]] = np.nan
    return p


# ---------------------------------------------------------------- evidence

def postmortem(df):
    """What did this game look like compared with the player's norm?"""
    df = df.copy()
    for name, a, b in [("tgt_vs_norm", "targets", "targets_roll3"),
                       ("carry_vs_norm", "carries", "carries_roll3"),
                       ("snap_vs_norm", "offense_pct", "offense_pct_roll3")]:
        if a in df.columns and b in df.columns:
            df[name] = df[a] - df[b]
    td_pts = 6 * (df.get("rushing_tds", 0) + df.get("receiving_tds", 0)) + 4 * df.get("passing_tds", 0)
    df["td_share"] = td_pts / df[TARGET].replace(0, np.nan)
    return df


def outlier_games(df, kind="boom", n=25):
    d = postmortem(df[df[kind] == 1])
    cols = ["player_display_name", "position", "season", "week", "team", "opp", TARGET, "pts_roll8", "z",
            "is_home", "opp_pct", "team_qb_roll3", "exp_margin", "wind",
            "tgt_vs_norm", "carry_vs_norm", "snap_vs_norm", "td_share"]
    return d.sort_values("z", key=abs, ascending=False)[[c for c in cols if c in d.columns]].head(n)


def lift_table(df, kind, by):
    d = df[df[kind].notna() & (df.pts_roll8 >= MIN_BASE)]
    t = d.groupby(by, observed=True)[kind].agg(rate="mean", events="sum", games="count")
    t["lift"] = t.rate / d[kind].mean()
    return t.round(3)


def report(n=20):
    stats = pd.read_parquet("data/player_stats.parquet")
    sched = pd.read_parquet("data/schedules.parquet")
    df, _, _ = prepare(stats, sched)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    d = df[df.pts_roll8 >= MIN_BASE]
    for kind in KINDS:
        print(f"\n===== {kind.upper()} base rate {d[kind].mean():.3f} "
              f"({int(d[kind].sum())} events in {int(d[kind].notna().sum())} games) =====")
        print(outlier_games(df, kind, n).round(2).to_string(index=False))
        splits = {
            "home/away (1=home)": d.is_home,
            "opponent (0=toughest,1=most generous)": pd.cut(d.opp_pct, [0, .33, .66, 1.0], labels=["tough", "avg", "generous"]),
            "own QB form (quartile)": pd.qcut(d.team_qb_roll3, 4, duplicates="drop"),
            "expected margin (neg = underdog)": pd.cut(d.exp_margin, [-30, -7, -3, 3, 7, 30]),
            "dome": d.is_dome,
            "wind mph": pd.cut(d.wind, [-1, 5, 10, 15, 40]),
            "position": d.position,
        }
        for name, s in splits.items():
            print(f"\n{kind} by {name}")
            print(lift_table(d, kind, s).to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        train_all()