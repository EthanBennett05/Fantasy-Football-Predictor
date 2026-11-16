import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

from ensemble import SeedEnsemble

warnings.filterwarnings("ignore", message=".*eval_set.*")

TARGET = "fantasy_points_ppr"
KEY = ["player_id", "season", "week"]
USAGE = ["targets", "carries", "attempts", "target_share", "air_yards_share", "offense_pct"]
MODEL_POSITIONS = ["QB", "RB", "WR", "TE"]
MODEL_DIR = Path("models")  # backtest.py switches this to models_backtest
TOP_N = {"QB": 24, "RB": 36, "WR": 48, "TE": 24, "K": 32, "DST": 32}  # players that matter for fantasy, per position

VAC_TEAM = {"targets": "vac_targets", "carries": "vac_carries", "attempts": "vac_attempts"}
VAC_POS = {"targets": "vac_targets_pos", "carries": "vac_carries_pos"}

LGB_PARAMS = dict(
    learning_rate=0.03, num_leaves=15, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1,
)


TUNED_PATH = Path("tuned.json")  # written by tune.py: per-position params, dropped feature groups, seed count


def load_tuned():
    return json.loads(TUNED_PATH.read_text()) if TUNED_PATH.exists() else {}


def model_path(name):
    return MODEL_DIR / f"{name}.joblib"


def col(df, name):
    return df[name].fillna(0.0) if name in df.columns else 0.0


def roll(df, name, n, by="player_id"):
    """Rolling mean of the PREVIOUS n rows (never includes the current game)."""
    return df.groupby(by)[name].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())


def team_games(sched):
    base = ["season", "week", "total_line", "roof", "temp", "wind"]
    home = sched[base + ["home_team", "away_team", "spread_line", "home_rest"]].rename(
        columns={"home_team": "team", "away_team": "opp", "home_rest": "rest"}
    )
    home["is_home"] = 1
    home["exp_margin"] = home.pop("spread_line")
    away = sched[base + ["away_team", "home_team", "spread_line", "away_rest"]].rename(
        columns={"away_team": "team", "home_team": "opp", "away_rest": "rest"}
    )
    away["is_home"] = 0
    away["exp_margin"] = -away.pop("spread_line")
    g = pd.concat([home, away])
    g["implied_total"] = (g.total_line + g.exp_margin) / 2
    g["is_dome"] = g.roof.isin(["dome", "closed"]).astype(int)
    return g.drop(columns=["roof"])


def add_vacated_usage(df, sched):
    """Usage that left the team since its previous game.

    For every team game, find players who played in the team's previous game but have no row in
    this one (injured, inactive, traded, cut). Their trailing-3-game usage is "vacated" volume
    that the remaining players should absorb. The model learns the real effect from history;
    at prediction time the OUT players simply have no row, so the same logic applies.
    """
    key = ["team", "season", "week"]
    reg = sched[sched.game_type == "REG"] if "game_type" in sched.columns else sched
    tg = team_games(reg)[key].drop_duplicates().sort_values(["team", "season", "week"]).reset_index(drop=True)
    tg["gnum"] = tg.groupby("team").cumcount()

    cols = [c for c in VAC_TEAM if c in df.columns]
    played = (
        df.loc[df[TARGET].notna(), ["player_id", "position"] + key + cols]
        .sort_values(["player_id", "season", "week"])
    )
    for c in cols:
        played[c] = played.groupby("player_id")[c].transform(lambda s: s.rolling(3, min_periods=1).mean()).fillna(0.0)
    played = played.merge(tg, on=key, how="inner")
    played["gnum_next"] = played.gnum + 1

    present = (
        df[["player_id"] + key].merge(tg, on=key, how="inner")[["player_id", "team", "gnum"]]
        .drop_duplicates().rename(columns={"gnum": "gnum_next"})
    )
    present["here"] = 1
    chk = played.merge(present, on=["player_id", "team", "gnum_next"], how="left")
    gone = chk[chk["here"].isna()]
    nxt = tg.rename(columns={"gnum": "gnum_next"})

    def agg(by, mapping):
        m = {k: v for k, v in mapping.items() if k in cols}
        a = gone.groupby(by)[list(m)].sum().rename(columns=m).reset_index()
        return a.merge(nxt, on=["team", "gnum_next"], how="inner").drop(columns="gnum_next"), list(m.values())

    team_v, team_cols = agg(["team", "gnum_next"], VAC_TEAM)
    pos_v, pos_cols = agg(["team", "gnum_next", "position"], VAC_POS)
    df = df.merge(team_v[key + team_cols], on=key, how="left")
    df = df.merge(pos_v[key + ["position"] + pos_cols], on=key + ["position"], how="left")
    for c in team_cols + pos_cols:
        df[c] = df[c].fillna(0.0)
    return df, team_cols + pos_cols


def add_slot_features(df):
    zero = pd.Series(0.0, index=df.index)
    metric = np.select(
        [df.position == "QB", df.position == "RB"],
        [df.get("attempts_roll3", zero).to_numpy(), df.get("carries_roll3", zero).to_numpy()],
        default=df.get("targets_roll3", zero).to_numpy(),
    )
    df["rank_metric"] = pd.Series(metric, index=df.index).fillna(0)
    df["slot"] = df.groupby(["team", "season", "week", "position"])["rank_metric"] \
                   .rank(ascending=False, method="first")

    t = (
        df[df.slot <= 3]
        .groupby(["opp", "position", "season", "week", "slot"])[TARGET].mean()
        .unstack("slot").reindex(columns=[1.0, 2.0, 3.0]).reset_index()
    )
    t.columns = ["opp", "position", "season", "week", "opp_s1", "opp_s2", "opp_s3"]
    t = t.sort_values(["opp", "position", "season", "week"])
    for c in ["opp_s1", "opp_s2", "opp_s3"]:
        t[c] = t.groupby(["opp", "position"])[c].transform(
            lambda s: s.shift(1).rolling(8, min_periods=3).mean()
        )
    df = df.merge(t, on=["opp", "position", "season", "week"], how="left")

    s = df.slot.clip(1, 3)
    df["opp_slot_allowed"] = np.where(s == 1, df.opp_s1, np.where(s == 2, df.opp_s2, df.opp_s3))
    df["opp_pos_allowed"] = df[["opp_s1", "opp_s2", "opp_s3"]].mean(axis=1)
    return df


YDS = {
    "QB": ["passing_yards", "rushing_yards"],
    "RB": ["rushing_yards", "receiving_yards"],
    "WR": ["receiving_yards"],
    "TE": ["receiving_yards"],
}
INCLUDE_TIER_HISTORY = False  # tested: no accuracy gain (see ablate); flip to True to retest
TIER_SHRINK = 4  # pseudo-games pulling a player's tier effect toward zero


def add_tier_history(df):
    """How does THIS player do against tough / average / generous defenses?

    Tier = the opponent's rolling 8-game yards allowed to the player's position, ranked within that
    week (1 = tough, 2 = average, 3 = generous). tier_effect = player's prior average in same-tier
    games minus their overall prior average, shrunk toward 0 when there are few such games.

    The tier itself is kept as the column `def_tier` so the split features can use it.
    """
    d = df.copy()
    d["yds"] = 0.0
    for pos, cols in YDS.items():
        m = d.position == pos
        have = [c for c in cols if c in d.columns]
        if have:
            d.loc[m, "yds"] = d.loc[m, have].fillna(0).sum(axis=1)
    t = d.groupby(["opp", "position", "season", "week"], as_index=False)["yds"].sum()
    t = t.sort_values(["opp", "position", "season", "week"])
    t["yds_allowed_roll8"] = t.groupby(["opp", "position"])["yds"].transform(
        lambda s: s.shift(1).rolling(8, min_periods=3).mean()
    )
    pct = t.groupby(["position", "season", "week"])["yds_allowed_roll8"].rank(pct=True)
    t["tier"] = np.where(pct.isna(), np.nan, np.where(pct <= 1 / 3, 1, np.where(pct <= 2 / 3, 2, 3)))
    df = df.merge(t[["opp", "position", "season", "week", "tier"]], on=["opp", "position", "season", "week"], how="left")

    df = df.sort_values(KEY).reset_index(drop=True)
    pts = df[TARGET]
    overall_mean = df.groupby("player_id")[TARGET].transform(lambda s: s.shift(1).expanding().mean())
    keys = [df.player_id, df.tier]
    tier_sum = pts.groupby(keys).transform(lambda s: s.shift(1).expanding().sum())
    tier_n = pts.groupby(keys).transform(lambda s: s.shift(1).expanding().count())
    tier_mean = tier_sum / tier_n.replace(0, np.nan)
    df["games_vs_tier"] = tier_n.where(df.tier.notna())
    df["tier_effect"] = ((tier_mean - overall_mean) * tier_n / (tier_n + TIER_SHRINK)).where(df.tier.notna())
    return df.rename(columns={"tier": "def_tier"})


INCLUDE_MATCHUPS = True  # opponent / circumstance / head-to-head features from matchups.py (see ENABLE there)


def build_features(stats, sched):
    # K and D/ST are not modeled; keeping them would pollute team totals and production share
    stats = stats[stats.position.isin(MODEL_POSITIONS)]
    df = stats.merge(team_games(sched), on=["season", "week", "team"], how="left")
    df = df.sort_values(KEY).reset_index(drop=True)

    # 1. Red zone opportunities (come from play-by-play in data.py)
    df["rz_targets"] = col(df, "rz_targets")
    df["rz_carries"] = col(df, "rz_carries")
    df["player_rz_opps"] = df["rz_targets"] + df["rz_carries"]

    # 2. Share of the team's fantasy production
    team_total_pts = df.groupby(["team", "season", "week"])[TARGET].transform("sum")
    df["prod_share"] = (df[TARGET] / team_total_pts.replace(0, np.nan)).fillna(0.0)

    # 3. Matchup-adjusted red-zone score
    df["team_rz_opps"] = df.groupby(["team", "season", "week"])["player_rz_opps"].transform("sum")
    opp_rz = df.groupby(["opp", "season", "week"])["player_rz_opps"].sum().reset_index()
    opp_rz.columns = ["opp", "season", "week", "opp_rz_allowed_raw"]
    opp_rz = opp_rz.sort_values(["opp", "season", "week"])
    opp_rz["opp_rz_allowed_roll8"] = opp_rz.groupby("opp")["opp_rz_allowed_raw"].transform(
        lambda s: s.shift(1).rolling(8, min_periods=3).mean()
    )
    df = df.merge(opp_rz[["opp", "season", "week", "opp_rz_allowed_roll8"]], on=["opp", "season", "week"], how="left")
    lg_rz = df["opp_rz_allowed_roll8"].mean()
    lg_rz = lg_rz if pd.notna(lg_rz) and lg_rz > 0 else 1.0
    df["rz_matchup_factor"] = (df["opp_rz_allowed_roll8"].fillna(lg_rz) / lg_rz).clip(0.5, 1.8)
    df["rz_context_opps"] = df["player_rz_opps"] * (df["team_rz_opps"] / 10.0).clip(0.5, 2.0) * df["rz_matchup_factor"]

    # 4. Player form (all shifted by one game: no leakage)
    df["pts_roll3"] = roll(df, TARGET, 3)
    df["pts_roll8"] = roll(df, TARGET, 8)
    df["pts_ewm"] = df.groupby("player_id")[TARGET].transform(
        lambda s: s.shift(1).ewm(halflife=3, min_periods=1).mean()
    )
    df["player_prod_share_roll3"] = roll(df, "prod_share", 3)
    df["rz_context_score_roll3"] = roll(df, "rz_context_opps", 3)
    df["games_played"] = df.groupby("player_id").cumcount()

    # Weeks since the previous game (bye = 2, injury return = bigger)
    abs_week = (df.season - df.season.min()) * 22 + df.week
    df["weeks_since"] = (abs_week - abs_week.groupby(df.player_id).shift(1)).clip(upper=10)

    usage_cols = [c for c in USAGE + ["rz_targets", "rz_carries", "player_rz_opps", "xfp"] if c in df.columns]
    for c in usage_cols:
        df[f"{c}_roll3"] = roll(df, c, 3)

    # 5. Team offense productivity
    team_offense = df.groupby(["team", "season", "week"]).agg(
        pass_yds=("passing_yards", "sum"), rush_yds=("rushing_yards", "sum")
    ).reset_index()
    team_offense["offense_yds"] = team_offense.pass_yds.fillna(0) + team_offense.rush_yds.fillna(0)
    tg = team_games(sched)[["season", "week", "team", "implied_total"]].drop_duplicates()
    team_offense = team_offense.merge(tg, on=["season", "week", "team"], how="left")
    team_offense = team_offense.sort_values(["team", "season", "week"])
    team_offense["offense_yds_roll3"] = roll(team_offense, "offense_yds", 3, by="team")
    team_offense["offense_implied_roll3"] = roll(team_offense, "implied_total", 3, by="team")
    df = df.merge(
        team_offense[["team", "season", "week", "offense_yds_roll3", "offense_implied_roll3"]],
        on=["team", "season", "week"], how="left",
    )

    # 6. Defense performance vs similar offenses (noisy: check with ablate())
    try:
        from similarity import get_similar_offense_feature
        sim_df = get_similar_offense_feature(stats, sched)
        df = df.merge(sim_df, on=["opp", "season", "week"], how="left")
    except Exception as e:
        print("WARNING: def_perf_vs_similar failed, filling with NaN:", repr(e))
        df["def_perf_vs_similar"] = np.nan

    # 7. Usage vacated by teammates who are no longer playing
    df, vac_cols = add_vacated_usage(df, sched)

    df = add_slot_features(df)
    df = add_tier_history(df)      # also provides def_tier

    # 8. Who the opponent is, and how the player does in these circumstances against defenses like it
    matchup_feats = []
    if INCLUDE_MATCHUPS:
        from matchups import add_matchup_features
        df, matchup_feats = add_matchup_features(df, sched)

    feats = [
        "pts_roll3", "pts_roll8", "pts_ewm", "player_prod_share_roll3", "games_played", "weeks_since",
        "exp_margin", "implied_total", "total_line", "is_home", "is_dome", "rest", "temp", "wind",
        "slot", "opp_slot_allowed", "opp_pos_allowed", "opp_s1", "opp_s2", "opp_s3",
        "rz_context_score_roll3", "offense_yds_roll3", "offense_implied_roll3", "def_perf_vs_similar",
    ] + (["tier_effect", "games_vs_tier"] if INCLUDE_TIER_HISTORY else []) \
      + matchup_feats \
      + vac_cols + [f"{c}_roll3" for c in usage_cols]

    return df, feats


# ---------------------------------------------------------------- evaluation

def weekly_rank_corr(v, pred_col, pos):
    """Average per-week Spearman among the players who matter (top-N by recent form)."""
    out = []
    for _, w in v.groupby(["season", "week"]):
        w = w.nlargest(TOP_N[pos], "pts_roll8")
        if len(w) >= 8 and w[pred_col].nunique() > 1:
            out.append(spearmanr(w[TARGET], w[pred_col])[0])
    return float(np.nanmean(out)) if out else float("nan")


def evaluate(valid, pred, pos):
    v = valid.assign(pred=pred)
    rows = {"model": "pred", "roll3": "pts_roll3", "roll8": "pts_roll8", "ewm": "pts_ewm"}
    parts = []
    for name, c in rows.items():
        ok = v[c].notna()
        parts.append(f"{name} MAE {mean_absolute_error(v.loc[ok, TARGET], v.loc[ok, c]):.2f} "
                     f"rank {weekly_rank_corr(v[ok], c, pos):.3f}")
    print(f"{pos}: " + " | ".join(parts))


# ---------------------------------------------------------------- training

def train_position_model(train, valid, features, pos):
    model = lgb.LGBMRegressor(n_estimators=1000, **LGB_PARAMS)
    model.fit(
        train[features], train[TARGET],
        eval_set=[(valid[features], valid[TARGET])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best = max(50, int(model.best_iteration_ or 400))
    evaluate(valid, model.predict(valid[features]), pos)
    return best


def train_models(df, features):
    """df is the output of build_features (may include upcoming rows with no target)."""
    MODEL_DIR.mkdir(exist_ok=True)
    tuned = load_tuned()
    for pos in MODEL_POSITIONS:
        d = df[df.position == pos].dropna(subset=["pts_roll3", TARGET])
        if d.empty:
            continue
        cfg = tuned.get(pos)
        if cfg:  # settings found by tune.py: regularization, pruned features, seed averaging
            keep = [f for f in features if f not in set(cfg.get("drop", []))]
            model = SeedEnsemble(keep, {**LGB_PARAMS, **cfg["params"]}, cfg["n_estimators"], cfg.get("seeds", 5))
            model.fit(d[features], d[TARGET])
            joblib.dump(model, model_path(pos))
            print(f"   {pos}: tuned {cfg.get('seeds', 5)}-seed ensemble, {len(keep)}/{len(features)} features, "
                  f"{cfg['n_estimators']} trees on {len(d)} games")
            continue
        last = d.season.max() - 1
        train, valid = d[d.season < last], d[d.season == last]
        best = train_position_model(train, valid, features, pos)
        model = lgb.LGBMRegressor(n_estimators=best, **LGB_PARAMS)
        model.fit(d[features], d[TARGET])
        joblib.dump(model, model_path(pos))
        print(f"   {pos}: final model uses {best} trees on {len(d)} games")


def walk_forward(df, features, pos, folds=3, n_estimators=300, params=None, seeds=1, seasons=None):
    """Honest comparison across seasons: for each validation season, train on everything BEFORE it and score on it.
    `seasons` picks the validation seasons explicitly; otherwise it is the last `folds` seasons.
    `params` overrides LGB_PARAMS; `seeds` > 1 averages that many models. Returns (mean MAE, mean weekly rank corr)."""
    d = df[df.position == pos].dropna(subset=["pts_roll3", TARGET])
    use = list(seasons) if seasons is not None else sorted(d.season.unique())[-folds:]
    p = {**LGB_PARAMS, **(params or {})}
    maes, ranks = [], []
    for s in use:
        train, valid = d[d.season < s], d[d.season == s]
        if train.empty or valid.empty:
            continue
        pred = np.mean([
            lgb.LGBMRegressor(n_estimators=n_estimators, random_state=k, **p).fit(train[features], train[TARGET]).predict(valid[features])
            for k in range(seeds)
        ], axis=0)
        maes.append(mean_absolute_error(valid[TARGET], pred))
        ranks.append(weekly_rank_corr(valid.assign(pred=pred), "pred", pos))
    return (float(np.mean(maes)) if maes else float("nan"), float(np.nanmean(ranks)) if ranks else float("nan"))


def feature_groups(features):
    """Named feature groups (only the columns actually in `features`) for ablation and pruning."""
    groups = {
        "similar_offense": ["def_perf_vs_similar"],
        "player_tier_history": ["tier_effect", "games_vs_tier"],
        "vacated": [f for f in features if f.startswith("vac_")],
        "red_zone": [f for f in features if "rz_" in f],
        "weather": ["temp", "wind", "is_dome"],
        "expected_pts": [f for f in features if f.startswith("xfp")],
        "snap_share": [f for f in features if f.startswith("offense_pct")],
    }
    from matchups import GROUPS
    groups.update({f"matchup_{g}": fs for g, fs in GROUPS.items()})
    out = {}
    for name, fs in groups.items():
        fs = [f for f in fs if f in features]
        if fs:
            out[name] = fs
    return out


def ablate(df, features, pos, groups=None, n_estimators=300, folds=3):
    """Retrain without a feature group and compare walk-forward MAE / rank (lower MAE, higher rank = better)."""
    groups = groups or feature_groups(features)
    mae, rank = walk_forward(df, features, pos, folds, n_estimators)
    print(f"{pos} all features: MAE {mae:.3f} rank {rank:.3f}")
    for name, fs in groups.items():
        mae2, rank2 = walk_forward(df, [f for f in features if f not in fs], pos, folds, n_estimators)
        print(f"  without {name:22s}: MAE {mae2:.3f} ({mae2 - mae:+.3f})  rank {rank2:.3f} ({rank2 - rank:+.3f})")


if __name__ == "__main__":
    from outliers import train_all  # trains the regression models and the boom/bust models
    train_all()