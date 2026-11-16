"""How a defense has fared against offenses that look like the one it is about to face.

Offenses are described by pass rate, yards per attempt, yards per carry and attempts
(rolling 8-game averages, shifted so a game never sees itself).
"""
import numpy as np
import pandas as pd

PROF = ["pass_rate", "ypa", "ypc", "attempts"]


def off_games(stats):
    s = (
        stats.groupby(["team", "season", "week"])[["attempts", "carries", "passing_yards", "rushing_yards"]]
        .sum().reset_index().rename(columns={"team": "off"})
    )
    s["pass_rate"] = s.attempts / (s.attempts + s.carries).replace(0, np.nan)
    s["ypa"] = s.passing_yards / s.attempts.replace(0, np.nan)
    s["ypc"] = s.rushing_yards / s.carries.replace(0, np.nan)
    return s.sort_values(["off", "season", "week"])


def pair_table(stats, sched):
    reg = sched[sched.game_type == "REG"]
    cols = ["season", "week", "off", "def_", "pts"]
    h = reg[["season", "week", "home_team", "away_team", "home_score"]].set_axis(cols, axis=1)
    a = reg[["season", "week", "away_team", "home_team", "away_score"]].set_axis(cols, axis=1)
    tg = pd.concat([h, a]).merge(
        off_games(stats)[["off", "season", "week"] + PROF],
        on=["off", "season", "week"],
        how="left",
    )
    tg = tg.sort_values(["off", "season", "week"]).reset_index(drop=True)
    for c in PROF + ["pts"]:
        tg[c + "_b"] = tg.groupby("off")[c].transform(lambda x: x.shift(1).rolling(8, min_periods=3).mean())
    tg["perf"] = tg.pts - tg.pts_b
    zc = [c + "_b" for c in PROF]
    mu, sd = tg[zc].mean(), tg[zc].std()
    tg[zc] = (tg[zc] - mu) / sd
    return tg


def add_similar_offense_feature(tg, k=4, min_prev=8):
    tg = tg.sort_values(["def_", "season", "week"]).reset_index(drop=True)
    Z = tg[[c + "_b" for c in PROF]].to_numpy(float)
    perf = tg.perf.to_numpy(float)
    sim = np.full(len(tg), np.nan)
    for idx in tg.groupby("def_").indices.values():
        for n, i in enumerate(idx):
            prev = idx[:n]
            prev = prev[~np.isnan(perf[prev]) & ~np.isnan(Z[prev]).any(axis=1)]
            if len(prev) < min_prev or np.isnan(Z[i]).any():
                continue
            near = prev[np.argsort(np.linalg.norm(Z[prev] - Z[i], axis=1))[:k]]
            sim[i] = perf[near].mean()
    tg["perf_vs_similar"] = sim
    return tg


def get_similar_offense_feature(stats, sched):
    """One row per (defense, season, week): how many points above/below its usual output the
    defense's k most similar past opponents scored. Positive = defense is generous to this type."""
    tg = add_similar_offense_feature(pair_table(stats, sched))
    res = tg[["def_", "season", "week", "perf_vs_similar"]].rename(
        columns={"def_": "opp", "perf_vs_similar": "def_perf_vs_similar"}
    )
    return res.drop_duplicates(subset=["opp", "season", "week"])