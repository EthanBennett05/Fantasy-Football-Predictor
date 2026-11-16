"""Kicker and D/ST projections, scored with your league's rules (see data.py).

Both are mostly driven by the game environment (Vegas implied points, total, weather) plus the team's
and opponent's recent tendencies, so the features are built per team-game and rolled with shift(1).
"""
import json
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

import train as T
from train import KEY, LGB_PARAMS, TARGET, team_games

warnings.filterwarnings("ignore", message=".*eval_set.*")

SKILL = ["QB", "RB", "WR", "TE"]
KD_PARAMS = dict(LGB_PARAMS, num_leaves=7, min_child_samples=100)  # tiny signal: keep the trees small

ENV = ["implied_total", "opp_implied", "total_line", "exp_margin", "is_home", "is_dome", "temp", "wind", "rest"]
K_FEATS = ["pts_roll3", "pts_roll8", "pts_ewm", "fg_att_roll8", "pat_att_roll8", "games_played",
           "pf_roll8", "off_yds_roll8", "opp_fg_att_against_roll8", "opp_pa_roll8"] + ENV
D_FEATS = ["pts_roll3", "pts_roll8", "pts_ewm", "sacks_roll8", "takeaways_roll8", "pa_roll8", "yds_allowed_roll8",
           "opp_pf_roll8", "opp_off_yds_roll8", "opp_to_roll8", "opp_sacks_suffered_roll8"] + ENV
FEATS = {"K": K_FEATS, "DST": D_FEATS}


def _roll(df, by, col, n):
    return df.groupby(by)[col].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())


def team_game_table(stats, sched):
    """One row per team-game (including the upcoming week): environment plus rolled team tendencies."""
    reg = sched[sched.game_type == "REG"]
    tg = team_games(reg).copy()
    tg["opp_implied"] = tg.total_line - tg.implied_total
    h = reg[["season", "week", "home_team", "home_score", "away_score"]].set_axis(["season", "week", "team", "pf", "pa"], axis=1)
    a = reg[["season", "week", "away_team", "away_score", "home_score"]].set_axis(["season", "week", "team", "pf", "pa"], axis=1)
    tg = tg.merge(pd.concat([h, a]), on=["season", "week", "team"], how="left")
    key = ["team", "season", "week"]

    sk = stats[stats.position.isin(SKILL)].copy()
    c = lambda n: sk[n].fillna(0) if n in sk.columns else 0
    sk["off_yds"] = c("passing_yards") + c("rushing_yards") - c("sack_yards_lost")
    sk["to_committed"] = c("passing_interceptions") + c("sack_fumbles_lost") + c("rushing_fumbles_lost") + c("receiving_fumbles_lost")
    sk["sacks_suffered"] = c("sacks_suffered")
    off = sk.groupby(key, as_index=False)[["off_yds", "to_committed", "sacks_suffered"]].sum()

    kk = stats[stats.position == "K"].copy()
    kk["fg_att"] = kk["fg_att"].fillna(0)
    ka = kk.groupby(key, as_index=False)["fg_att"].sum().rename(columns={"fg_att": "fg_att_for"})

    dd = stats[stats.position == "DST"].copy()
    dd["takeaways"] = dd["def_interceptions"].fillna(0) + dd["fumble_recovery_opp"].fillna(0)
    dd = dd[key + ["def_sacks", "takeaways", "dst_pa", "dst_yds_allowed"]]

    tg = tg.merge(off, on=key, how="left").merge(ka, on=key, how="left").merge(dd, on=key, how="left")
    tg = tg.sort_values(["team", "season", "week"]).reset_index(drop=True)

    # what opposing kickers attempted against this defense = the opponent's own attempts that game
    opp_fg = tg[key + ["fg_att_for"]].rename(columns={"team": "opp", "fg_att_for": "fg_att_against"})
    tg = tg.merge(opp_fg, on=["opp", "season", "week"], how="left").sort_values(["team", "season", "week"]).reset_index(drop=True)

    for name, src, n in [("pf_roll8", "pf", 8), ("off_yds_roll8", "off_yds", 8), ("to_roll8", "to_committed", 8),
                         ("sacks_suffered_roll8", "sacks_suffered", 8), ("sacks_roll8", "def_sacks", 8),
                         ("takeaways_roll8", "takeaways", 8), ("pa_roll8", "pa", 8),
                         ("yds_allowed_roll8", "dst_yds_allowed", 8), ("fg_att_against_roll8", "fg_att_against", 8)]:
        if src in tg.columns:
            tg[name] = _roll(tg, "team", src, n)
    return tg


def build_kdst_features(stats, sched):
    """Returns (kicker frame, D/ST frame) with features for every played game plus the upcoming rows."""
    tg = team_game_table(stats, sched)
    key = ["team", "season", "week"]
    ctx = ["opp"] + ENV + ["pf_roll8", "off_yds_roll8", "to_roll8", "sacks_suffered_roll8", "sacks_roll8",
                           "takeaways_roll8", "pa_roll8", "yds_allowed_roll8", "fg_att_against_roll8"]
    ctx = [c for c in ctx if c in tg.columns]
    own = tg[key + ctx]
    opp = tg[key + ["pf_roll8", "off_yds_roll8", "to_roll8", "sacks_suffered_roll8", "pa_roll8", "fg_att_against_roll8"]].rename(
        columns={"team": "opp", "pf_roll8": "opp_pf_roll8", "off_yds_roll8": "opp_off_yds_roll8",
                 "to_roll8": "opp_to_roll8", "sacks_suffered_roll8": "opp_sacks_suffered_roll8",
                 "pa_roll8": "opp_pa_roll8", "fg_att_against_roll8": "opp_fg_att_against_roll8"})

    def add_form(df, extra=()):
        df = df.sort_values(KEY).reset_index(drop=True)
        df["pts_roll3"] = _roll(df, "player_id", TARGET, 3)
        df["pts_roll8"] = _roll(df, "player_id", TARGET, 8)
        df["pts_ewm"] = df.groupby("player_id")[TARGET].transform(lambda s: s.shift(1).ewm(halflife=3, min_periods=1).mean())
        df["games_played"] = df.groupby("player_id").cumcount()
        for c in extra:
            df[f"{c}_roll8"] = _roll(df, "player_id", c, 8)
        return df

    def attach(df):
        df = df.merge(own, on=key, how="left")
        df = df.merge(opp, on=["opp", "season", "week"], how="left")
        return df

    k = stats[stats.position == "K"].copy()
    k["pat_att"] = k["pat_att"].fillna(0)
    k["fg_att"] = k["fg_att"].fillna(0)
    # own-team stats that are also kicker features share names: drop the team-level copies first
    k = attach(add_form(k, extra=("fg_att", "pat_att")))

    d = stats[stats.position == "DST"].copy()
    d = attach(add_form(d))
    return k, d


def _split(df, feats):
    d = df.dropna(subset=["pts_roll3", TARGET])
    last = d.season.max() - 1
    return d[d.season < last], d[d.season == last], d


def _evaluate(valid, pred, pos):
    v = valid.assign(pred=pred)
    parts = []
    for name, c in {"model": "pred", "roll3": "pts_roll3", "roll8": "pts_roll8", "ewm": "pts_ewm"}.items():
        ok = v[c].notna()
        ranks = []
        for _, w in v[ok].groupby(["season", "week"]):
            if len(w) >= 8 and w[c].nunique() > 1:
                ranks.append(spearmanr(w[TARGET], w[c])[0])
        parts.append(f"{name} MAE {mean_absolute_error(v.loc[ok, TARGET], v.loc[ok, c]):.2f} "
                     f"rank {np.nanmean(ranks) if ranks else float('nan'):.3f}")
    print(f"{pos}: " + " | ".join(parts))


def train_kdst(kdf, ddf):
    T.MODEL_DIR.mkdir(exist_ok=True)
    for pos, df in (("K", kdf), ("DST", ddf)):
        feats = FEATS[pos]
        train, valid, full = _split(df, feats)
        m = lgb.LGBMRegressor(n_estimators=1000, **KD_PARAMS)
        m.fit(train[feats], train[TARGET], eval_set=[(valid[feats], valid[TARGET])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        best = max(30, int(m.best_iteration_ or 200))
        _evaluate(valid, m.predict(valid[feats]), pos)
        final = lgb.LGBMRegressor(n_estimators=best, **KD_PARAMS).fit(full[feats], full[TARGET])
        joblib.dump(final, T.model_path(pos))
        print(f"   {pos}: final model uses {best} trees on {len(full)} games")
    meta_path().write_text(json.dumps({"features": FEATS, "trained_through": _latest(ddf)}))


def _latest(df):
    p = df[df[TARGET].notna()].sort_values(["season", "week"]).iloc[-1]
    return [int(p.season), int(p.week)]


def meta_path():
    return T.MODEL_DIR / "kdst_meta.json"


def kdst_current(trained_through):
    if not (T.model_path("K").exists() and T.model_path("DST").exists() and meta_path().exists()):
        return False
    meta = json.loads(meta_path().read_text())
    return meta.get("features") == FEATS and meta.get("trained_through") == trained_through


def with_upcoming_rows(stats, season, week, playing):
    """Adds one D/ST row per playing team and a row for each kicker who played recently for one."""
    d = pd.DataFrame({"team": sorted(playing)})
    d["player_id"] = "DST_" + d.team
    d["player_display_name"] = d.team + " D/ST"
    d["position"] = "DST"
    k = stats[stats.position == "K"].sort_values(["season", "week"]).groupby("player_id").tail(1)
    k = k[(k.season == season) & (k.week >= week - 3) & k.team.isin(playing)][["player_id", "player_display_name", "team", "position"]]
    fut = pd.concat([d, k], ignore_index=True)
    fut["season"], fut["week"] = season, week
    return pd.concat([stats, fut], ignore_index=True)


def predict_kdst(stats_cut, sched, season, week, playing, matchups, top=6):
    """stats_cut: ALL positions, history only. Returns rows shaped like the skill predictions."""
    allrows = with_upcoming_rows(stats_cut, season, week, playing)
    kdf, ddf = build_kdst_features(allrows, sched)
    latest = _latest(ddf)
    if not kdst_current(latest):
        print("Kicker / D/ST models missing or out of date: retraining...")
        train_kdst(kdf, ddf)
    out = []
    for pos, df in (("K", kdf), ("DST", ddf)):
        feats = FEATS[pos]
        p = df[(df.season == season) & (df.week == week) & df.pts_roll3.notna()].reset_index(drop=True)
        if p.empty:
            continue
        model = joblib.load(T.model_path(pos))
        contrib = model.predict(p[feats], pred_contrib=True)
        p["predicted_pts"] = contrib.sum(axis=1)
        p["c_base"] = contrib[:, -1]
        drivers = []
        for i in range(len(p)):
            order = np.argsort(-np.abs(contrib[i, :-1]))[:top]
            drivers.append([(feats[j], float(p.loc[i, feats[j]]), round(float(contrib[i, j]), 2)) for j in order])
        p["kd_drivers"] = pd.Series(drivers, index=p.index, dtype=object)
        p["position"] = pos
        keep = ["player_id", "player_display_name", "position", "team", "predicted_pts", "c_base", "kd_drivers",
                "pts_roll3", "pts_roll8", "pts_ewm"] + [f for f in feats if f not in ("pts_roll3", "pts_roll8", "pts_ewm")]
        out.append(p[[c for c in keep if c in p.columns]])
    if not out:
        return pd.DataFrame()
    res = pd.concat(out, ignore_index=True).merge(matchups, on="team", how="left")
    res["predicted_pts"] = res.predicted_pts.round(1)
    res["injury_status"] = "Active"
    res["elevated_role"] = False
    return res


if __name__ == "__main__":
    stats = pd.read_parquet("data/player_stats.parquet")
    sched = pd.read_parquet("data/schedules.parquet")
    k, d = build_kdst_features(stats, sched)
    train_kdst(k, d)