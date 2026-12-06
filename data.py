import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import nflreadpy as nfl

try:
    import fcntl
except ImportError:  # Windows: no locking, everything else still works
    fcntl = None

SEASONS = list(range(2018, 2027))
TARGET = "fantasy_points_ppr"
SKILL = ["QB", "RB", "WR", "TE"]


def col(df, name):
    return df[name].fillna(0) if name in df.columns else 0


def save_parquet(df, path):
    """Write to a temp file, then swap it in, so readers never see a half-written file."""
    tmp = f"{path}.tmp"
    df.to_parquet(tmp)
    os.replace(tmp, path)


@contextmanager
def refresh_lock():
    """Yields True if this process may refresh, False if another data.py run is already going."""
    Path("data").mkdir(exist_ok=True)
    f = open("data/.refresh.lock", "w")
    try:
        if fcntl:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
        yield True
    finally:
        f.close()  # closing the file also releases the lock


def kicker_points(k):
    return (
        3 * (col(k, "fg_made_0_19") + col(k, "fg_made_20_29") + col(k, "fg_made_30_39"))
        + 4 * col(k, "fg_made_40_49")
        + 5 * col(k, "fg_made_50_59")
        + 6 * col(k, "fg_made_60_")
        + col(k, "pat_made")
        - col(k, "fg_missed")
    )


# League D/ST scoring (ESPN settings): points-allowed and yards-allowed tiers. Unlisted tiers score 0.
# Edit these if your league's scoring changes.
PA_TIERS = [(0, 5), (6, 4), (13, 3), (17, 1), (27, 0), (34, -1), (45, -3)]   # (max points allowed, pts); beyond: -5
PA_BEYOND = -5
YDS_TIERS = [(99, 5), (199, 3), (299, 2), (349, 0), (399, -1), (449, -3), (499, -5), (549, -6)]
YDS_BEYOND = -7


def _tier_points(values, tiers, beyond):
    v = np.asarray(values, dtype=float)
    out = np.full(v.shape, float(beyond))
    for limit, pts in reversed(tiers):
        out = np.where(v <= limit, pts, out)
    return out


def dst_rows(raw, sched):
    cols = [
        c for c in [
            "def_sacks", "def_interceptions", "fumble_recovery_opp", "def_tds", "def_safeties",
            "special_teams_tds", "def_fg_blocks", "def_pat_blocks", "def_punt_blocks",
        ] if c in raw.columns
    ]
    print("D/ST columns used:", cols)
    d = raw.groupby(["team", "season", "week"])[cols].sum().reset_index()

    played = sched[sched.home_score.notna() & (sched.game_type == "REG")]
    games = pd.concat([
        played[["season", "week", "home_team", "away_team", "away_score"]].set_axis(["season", "week", "team", "opp", "pa"], axis=1),
        played[["season", "week", "away_team", "home_team", "home_score"]].set_axis(["season", "week", "team", "opp", "pa"], axis=1),
    ])
    # yards the opponent's offense gained (net of sack yards), taken from the skill-player rows
    off = raw[raw.position.isin(SKILL)].copy()
    off["yds"] = col(off, "passing_yards") + col(off, "rushing_yards") - col(off, "sack_yards_lost")
    off = off.groupby(["team", "season", "week"], as_index=False)["yds"].sum().rename(columns={"team": "opp", "yds": "yds_allowed"})
    d = d.merge(games, on=["team", "season", "week"], how="inner").merge(off, on=["opp", "season", "week"], how="left")
    d["yds_allowed"] = d["yds_allowed"].fillna(d["yds_allowed"].median())

    pts = (
        1 * d.get("def_sacks", 0)
        + 2 * d.get("def_interceptions", 0)
        + 2 * d.get("fumble_recovery_opp", 0)
        + 2 * d.get("def_safeties", 0)
        + 2 * (d.get("def_fg_blocks", 0) + d.get("def_pat_blocks", 0) + d.get("def_punt_blocks", 0))
        + 6 * (d.get("def_tds", 0) + d.get("special_teams_tds", 0))
    )
    d[TARGET] = pts + _tier_points(d.pa, PA_TIERS, PA_BEYOND) + _tier_points(d.yds_allowed, YDS_TIERS, YDS_BEYOND)
    d["player_id"] = "DST_" + d.team
    d["player_display_name"] = d.team + " D/ST"
    d["position"] = "DST"
    d["season_type"] = "REG"
    return d.drop(columns=["opp"]).rename(columns={"pa": "dst_pa", "yds_allowed": "dst_yds_allowed"})


def fetch_snap_counts():
    """Snap counts are keyed by PFR id, so map to the gsis id used everywhere else."""
    try:
        snaps = nfl.load_snap_counts(SEASONS).to_pandas()
        if "game_type" in snaps.columns:
            snaps = snaps[snaps.game_type == "REG"]
        players = nfl.load_players().to_pandas()[["gsis_id", "pfr_id"]].dropna().drop_duplicates("pfr_id")
        snaps = snaps.merge(players, left_on="pfr_player_id", right_on="pfr_id", how="inner")
        snaps = snaps.rename(columns={"gsis_id": "player_id"})
        snaps = snaps[["player_id", "season", "week", "offense_pct"]]
        snaps = snaps.groupby(["player_id", "season", "week"], as_index=False)["offense_pct"].max()
        print("Snap counts loaded:", len(snaps), "rows")
        return snaps
    except Exception as e:
        print("Snap counts download failed (continuing without snap share):", repr(e))
        return pd.DataFrame(columns=["player_id", "season", "week", "offense_pct"])


def fetch_redzone():
    """Red-zone targets and carries per player-week from play-by-play (inside the 20)."""
    try:
        pbp = nfl.load_pbp(SEASONS).select([
            "season", "week", "season_type", "yardline_100", "pass_attempt", "rush_attempt",
            "sack", "receiver_player_id", "rusher_player_id",
        ]).to_pandas()
        pbp = pbp[(pbp.season_type == "REG") & (pbp.yardline_100 <= 20)]
        rec = pbp[(pbp.pass_attempt == 1) & pbp.receiver_player_id.notna()]
        rec = rec.groupby(["receiver_player_id", "season", "week"]).size().rename("rz_targets").reset_index()
        rec = rec.rename(columns={"receiver_player_id": "player_id"})
        rus = pbp[(pbp.rush_attempt == 1) & pbp.rusher_player_id.notna()]
        rus = rus.groupby(["rusher_player_id", "season", "week"]).size().rename("rz_carries").reset_index()
        rus = rus.rename(columns={"rusher_player_id": "player_id"})
        rz = rec.merge(rus, on=["player_id", "season", "week"], how="outer").fillna(0.0)
        print("Red-zone rows:", len(rz))
        return rz
    except Exception as e:
        print("Play-by-play red-zone download failed (continuing without it):", repr(e))
        return pd.DataFrame(columns=["player_id", "season", "week", "rz_targets", "rz_carries"])


def fetch_expected_points():
    """Expected fantasy points from usage (nflverse ff_opportunity). Optional."""
    try:
        o = nfl.load_ff_opportunity(SEASONS).to_pandas()
        o = o[["player_id", "season", "week", "total_fantasy_points_exp"]].rename(
            columns={"total_fantasy_points_exp": "xfp"}
        )
        o["season"] = pd.to_numeric(o["season"], errors="coerce")
        o["week"] = pd.to_numeric(o["week"], errors="coerce")
        o = o.dropna(subset=["season", "week"]).astype({"season": "int64", "week": "int64"})
        o = o.groupby(["player_id", "season", "week"], as_index=False)["xfp"].sum()
        print("Expected points rows:", len(o))
        return o
    except Exception as e:
        print("Expected points download failed (continuing without it):", repr(e))
        return pd.DataFrame(columns=["player_id", "season", "week", "xfp"])


def fetch_injuries():
    try:
        injuries = nfl.load_injuries([SEASONS[-1]]).to_pandas()
        save_parquet(injuries, "data/injuries.parquet")
        print("Updated injury reports saved.")
    except Exception as e:
        print("Injury data download failed:", repr(e))


def fetch_depth_charts():
    """Latest depth chart snapshot per player, e.g. WR2. Columns are gsis_id / pos_abb / pos_rank."""
    try:
        dc = nfl.load_depth_charts([SEASONS[-1]]).to_pandas()
        dc = dc[dc.pos_abb.isin(SKILL)].copy()
        dc = dc.sort_values("dt").groupby("gsis_id").tail(1)
        dc["depth"] = dc.pos_abb + dc.pos_rank.astype("Int64").astype(str)
        dc = dc.rename(columns={"gsis_id": "player_id"})[["player_id", "depth"]]
        save_parquet(dc, "data/depth_charts.parquet")
        print("Depth chart rows:", len(dc))
    except Exception as e:
        print("Depth chart download failed (app will skip it):", repr(e))


def load():
    Path("data").mkdir(exist_ok=True)
    raw = nfl.load_player_stats(SEASONS).to_pandas()
    raw = raw[raw.season_type == "REG"]
    sched = nfl.load_schedules(SEASONS).to_pandas()

    skill = raw[raw.position.isin(SKILL)].copy()

    # Snap share: leave missing as NaN (unknown is not 0%)
    snaps = fetch_snap_counts()
    skill = skill.merge(snaps, on=["player_id", "season", "week"], how="left")

    # Red zone: a skill player with no red-zone plays really did have 0
    rz = fetch_redzone()
    skill = skill.merge(rz, on=["player_id", "season", "week"], how="left")
    for c in ["rz_targets", "rz_carries"]:
        if c in skill.columns:
            skill[c] = skill[c].fillna(0.0)

    xfp = fetch_expected_points()
    if not xfp.empty:
        skill = skill.merge(xfp, on=["player_id", "season", "week"], how="left")

    kick = raw[raw.position == "K"].copy()
    kick[TARGET] = kicker_points(kick)
    dst = dst_rows(raw, sched)

    stats = pd.concat([skill, kick, dst], ignore_index=True)
    save_parquet(stats, "data/player_stats.parquet")
    save_parquet(sched, "data/schedules.parquet")

    fetch_depth_charts()
    fetch_injuries()
    return stats


if __name__ == "__main__":
    with refresh_lock() as got_lock:
        if not got_lock:
            print("Another data.py refresh is already running; skipping this one.")
        else:
            s = load()
            print("Player stats dataset shape:", s.shape)
            print(s.groupby("position")[TARGET].agg(["count", "mean"]).round(2))