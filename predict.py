import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import kdst
import train as T
from outliers import (MIN_BASE, SD_FLOOR, latest_played, models_current, prepare, score_outliers,
                      train_from_prepared)
from train import MODEL_POSITIONS, TARGET

warnings.filterwarnings("ignore", message=".*eval_set.*")

OUT_STATUSES = ["Out", "IR", "Reserve/Injured", "PUP", "Doubtful", "Suspended"]


def _load_depths():
    path = Path("data/depth_charts.parquet")
    if not path.exists():
        return pd.DataFrame(columns=["player_id", "depth"])
    depths = pd.read_parquet(path)
    if not {"player_id", "depth"} <= set(depths.columns):
        return pd.DataFrame(columns=["player_id", "depth"])
    return depths[["player_id", "depth"]].drop_duplicates("player_id")


def _injury_map(season, week):
    path = Path("data/injuries.parquet")
    if not path.exists():
        return {}
    inj = pd.read_parquet(path)
    if inj.empty or "gsis_id" not in inj.columns:
        return {}
    status_col = "report_status" if "report_status" in inj.columns else "status"
    if status_col not in inj.columns:
        return {}
    if "season" in inj.columns:
        inj = inj[inj.season == season]
    if "week" in inj.columns:
        inj = inj[inj.week == week]
    inj = inj.dropna(subset=["gsis_id", status_col])
    return dict(zip(inj["gsis_id"], inj[status_col]))


def _empty(season, week, features):
    cols = ["player_display_name", "position", "team", "opponent", "predicted_pts", "depth",
            "injury_status", "elevated_role", "p_boom", "p_bust",
            "floor_pts", "ceiling_pts", "boom_minus_bust", "range", "actual_pts", "played"]
    empty = pd.DataFrame(columns=cols).astype({"predicted_pts": "float64"})
    lg = pd.DataFrame(index=pd.Index(MODEL_POSITIONS, name="position"),
                      columns=["opp_s1", "opp_s2", "opp_s3"], dtype="float64")
    return empty, season, week, features, lg


def predict(as_of=None):
    """Live predictions for the current week (the first week with an unplayed game), or, with
    as_of=(season, week), a backtest. Either way the models and features only see games BEFORE
    that week (backtest models are trained in models_backtest/). Real results for players who
    have already played are attached as actual_pts / played."""
    prev_dir = T.MODEL_DIR
    T.MODEL_DIR = Path("models_backtest") if as_of else Path("models")
    try:
        return _predict(as_of)
    finally:
        T.MODEL_DIR = prev_dir


def _predict(as_of):
    stats_full = pd.read_parquet("data/player_stats.parquet")  # includes K and DST rows
    stats_all = stats_full[stats_full.position.isin(MODEL_POSITIONS)].copy()
    sched = pd.read_parquet("data/schedules.parquet")

    if as_of:
        season, week = int(as_of[0]), int(as_of[1])
    else:
        upcoming = sched[sched.home_score.isna()].sort_values(["season", "week"])
        if upcoming.empty:
            raise ValueError("No upcoming games in data/schedules.parquet. Re-run data.py.")
        season, week = int(upcoming.iloc[0].season), int(upcoming.iloc[0].week)

    # The WHOLE week, including games that were already played, so players who have finished
    # their game still get a (pre-game) projection next to their actual points.
    games = sched[(sched.season == season) & (sched.week == week) & (sched.game_type == "REG")]
    if games.empty:
        raise ValueError(f"No regular-season games found for {season} week {week}.")
    playing = set(games.home_team) | set(games.away_team)

    # Features and models only ever see history before this week (no leakage from games already played)
    before = (stats_all.season < season) | ((stats_all.season == season) & (stats_all.week < week))
    stats = stats_all[before].copy()
    full_before = (stats_full.season < season) | ((stats_full.season == season) & (stats_full.week < week))
    stats_kd = stats_full[full_before].copy()

    home = pd.DataFrame({"team": games.home_team, "opponent": "vs " + games.away_team})
    away = pd.DataFrame({"team": games.away_team, "opponent": "@ " + games.home_team})
    matchups = pd.concat([home, away]).drop_duplicates("team")

    # Players from the last few games on teams that play this week
    latest = stats.sort_values(["season", "week"]).groupby("player_id").tail(1)
    latest = latest[(latest.season == season) & (latest.week >= week - 3) & (latest.team.isin(playing))].copy()
    inj_map = _injury_map(season, week)
    latest["injury_status"] = latest["player_id"].map(inj_map).astype(object).fillna("Active")

    missing_players = latest[latest["injury_status"].isin(OUT_STATUSES)]
    active = latest[~latest["injury_status"].isin(OUT_STATUSES)]

    # Only ACTIVE players get a row for this week. Players who are out simply have no row, which is
    # exactly how the vacated-usage features were built historically (a teammate who didn't play).
    future = active[["player_id", "player_display_name", "position", "team"]].copy()
    future["season"], future["week"] = season, week

    df, feats, ofeats = prepare(pd.concat([stats, future], ignore_index=True), sched)

    if not models_current(feats, ofeats, latest_played(df)):
        print("Models are missing or out of date: retraining...")
        train_from_prepared(df, feats, ofeats)

    df = df[
        (df.season == season) & (df.week == week) & df.player_id.isin(future.player_id) & df.pts_roll3.notna()
    ].copy()
    df["injury_status"] = df.player_id.map(inj_map).astype(object).fillna("Active")

    out = []
    for pos in MODEL_POSITIONS:
        p = df[df.position == pos].reset_index(drop=True)
        if p.empty:
            continue
        model = joblib.load(T.model_path(pos))
        # Exact SHAP contributions: base value + sum of feature impacts == prediction
        contrib = model.predict(p[feats], pred_contrib=True)
        c = pd.DataFrame(contrib[:, :-1], columns=[f"c_{f}" for f in feats], index=p.index)
        p = pd.concat([p, c], axis=1)
        p["c_base"] = contrib[:, -1]
        p["predicted_pts"] = contrib.sum(axis=1)
        p = score_outliers(p, pos, ofeats)  # also adds floor_pts / ceiling_pts / boom_minus_bust
        out.append(p)

    if not out:
        return _empty(season, week, feats)

    res = pd.concat(out, ignore_index=True).merge(matchups, on="team", how="left")
    res = res.merge(_load_depths(), on="player_id", how="left")
    res["depth"] = res["depth"].astype("string")
    res["predicted_pts"] = res.predicted_pts.round(1)

    # Attach Kicker and Defense predictions before calculating slot ranks
    kd = predict_kd(stats_kd, sched, season, week, playing, matchups)
    if not kd.empty:
        res = pd.concat([res, kd], ignore_index=True)

    # Teammates' usage that just left (injured/inactive) lands on this player's position group
    vac_t = res["vac_targets_pos"].fillna(0) if "vac_targets_pos" in res.columns else 0
    vac_c = res["vac_carries_pos"].fillna(0) if "vac_carries_pos" in res.columns else 0
    slot_val = res["slot"] if "slot" in res.columns else 99

    res["elevated_role"] = (
        (res.position != "QB") & (~res.position.isin(["DST", "D/ST", "K"])) & (slot_val <= 3)
        & ((vac_t >= 4) | (vac_c >= 4))
    )

    # Toughness rank of the opponent against each slot (1 = toughest defense for that position)
    for k in (1, 2, 3):
        if f"opp_s{k}" in res.columns:
            res[f"opp_s{k}_rank"] = res.groupby("position")[f"opp_s{k}"].rank(method="dense")

    res = res.sort_values("predicted_pts", ascending=False)

    if not missing_players.empty:
        miss = missing_players[["player_id", "player_display_name", "position", "team", "injury_status"]].copy()
        miss = miss.merge(matchups, on="team", how="left").merge(_load_depths(), on="player_id", how="left")
        miss["depth"] = miss["depth"].astype("string")
        miss["predicted_pts"] = 0.0
        miss["elevated_role"] = False
        res = pd.concat([res, miss], ignore_index=True)

    # Real results: only exist for players whose game is final and already in data/player_stats.parquet
    res = _attach_actuals(res, stats_full, season, week)
    res["played"] = res.actual_pts.notna()
    res["actual_vs_proj"] = (res.actual_pts - res.predicted_pts).round(1)

    # Display range, e.g. "6–22" (floor to ceiling); blank where there is no range (K, D/ST)
    if {"floor_pts", "ceiling_pts"} <= set(res.columns):
        lo = res.floor_pts.round(0).astype("Int64").astype(str)
        hi = res.ceiling_pts.round(0).astype("Int64").astype(str)
        res["range"] = (lo + "–" + hi).where(res.floor_pts.notna() & res.ceiling_pts.notna(), "")
    else:
        res["range"] = ""

    lg = (
        res[res.predicted_pts > 0]
        .groupby("position")[["opp_s1", "opp_s2", "opp_s3"]]
        .mean()
        .reindex(MODEL_POSITIONS)
        .rename_axis("position")
    )
    return res, season, week, feats, lg


def predict_kd(stats_kd, sched, season, week, playing, matchups):
    try:
        return kdst.predict_kdst(stats_kd, sched, season, week, playing, matchups)
    except Exception as e:  # never let kicker/defense problems take down the skill-position predictions
        print("WARNING: kicker/D/ST projections failed:", repr(e))
        return pd.DataFrame()


def _attach_actuals(res, stats_all, season, week):
    """Real results for this week (NaN for anyone who has not played), plus whether each game was a
    boom/bust by the same definition."""
    a = stats_all[(stats_all.season == season) & (stats_all.week == week)]
    cols = ["player_id", TARGET] + (["offense_pct"] if "offense_pct" in a.columns else [])
    a = a[cols].rename(columns={TARGET: "actual_pts", "offense_pct": "actual_snap"})
    a = a.drop_duplicates("player_id")
    res = res.merge(a, on="player_id", how="left")
    base, sd = res.get("pts_roll8"), res.get("pts_std8")
    if base is None or sd is None:
        return res
    skill_only = res.position.isin(MODEL_POSITIONS)
    z = (res.actual_pts - base) / sd.clip(lower=SD_FLOOR)
    ok = res.actual_pts.notna() & (base >= MIN_BASE) & sd.notna() & skill_only
    res["actual_boom"] = np.where(ok, ((z >= 2) & (res.actual_pts - base >= 8)).astype(float), np.nan)
    bust = ((z <= -1.5) & (res.actual_pts <= 0.5 * base)).astype(float)
    left_early = (res.get("actual_snap", np.nan) < 0.5 * res.get("offense_pct_roll3", np.nan))
    res["actual_bust"] = np.where(ok & ~left_early.fillna(False), bust, np.nan)
    return res


if __name__ == "__main__":
    res, season, week, feats, lg = predict()
    print(f"{season} week {week}")
    cols = ["player_display_name", "position", "team", "opponent", "predicted_pts", "range", "boom_minus_bust",
            "actual_pts", "p_boom", "p_bust", "injury_status", "elevated_role"]
    print(res[[c for c in cols if c in res.columns]].head(25).round(3).to_string(index=False))