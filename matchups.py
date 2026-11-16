"""Opponent- and circumstance-aware features.

Everything here is computed AS OF each game: a game only ever sees earlier games, and the opponent
quality used for a game is the opponent's rolling form going into it (never its final season numbers).

Groups (toggle in ENABLE; `python experiment.py` measures which ones actually help):

  opp_profile  how good the opposing DEFENSE is: points / pass yards / rush yards / sacks it allows, and how
               differently it plays in this game's circumstances (home vs road, indoors vs outdoors)
  adj_form     the player's recent points OVER what that opponent normally gives up to his slot
               (schedule-adjusted form: 12 pts against the best defense is better than 12 against the worst)
  splits       the player's own home/away, indoor/outdoor and defense-tier splits, measured on that
               opponent-adjusted scale, plus raw TD-per-game splits (shrunk toward 0 when games are few)
  h2h          how the player has done against THIS specific opponent before (heavily shrunk)
  circ_sim     pooled across players of the position: how much players beat their baseline in the past
               games most similar to this one (home, roof, opponent strength, spread, total, wind, temp)

Called from train.build_features after add_slot_features and add_tier_history (needs slot, opp_slot_allowed,
opp_pos_allowed and def_tier).
"""
import numpy as np
import pandas as pd

from train import KEY, TARGET, col, roll

ENABLE = {"opp_profile": True, "adj_form": True, "splits": True, "h2h": True, "circ_sim": True}

# Cells for the player-level splits. is_home: 1 home / 0 away. is_dome: 1 indoors (dome or closed roof).
# def_tier: 1 tough / 2 average / 3 generous defense against the player's position that week.
SPLITS = {
    "home": ["is_home"],
    "roof": ["is_dome"],
    "tier": ["def_tier"],
    "home_tier": ["is_home", "def_tier"],
    "roof_tier": ["is_dome", "def_tier"],
}
SPLIT_SHRINK = {1: 8, 2: 16}   # pseudo-games pulling a delta toward 0 (more for the sparser crossed cells)
H2H_SHRINK = 4                 # pseudo-games for the head-to-head delta
CIRC_SCALE = {"is_home": 1.0, "is_dome": 1.0, "opp_strength": 0.35, "exp_margin": 7.0,
              "implied_total": 5.0, "wind": 8.0, "temp": 15.0}   # divisors that put each circumstance on a comparable scale
CIRC_K, CIRC_MIN_PREV, CIRC_MIN_BASE = 40, 300, 3.0

GROUPS = {
    "opp_profile": ["opp_pa_roll8", "opp_pass_yds_roll8", "opp_rush_yds_roll8", "opp_sacks_roll8",
                    "opp_venue_gap", "opp_roof_gap"],
    "adj_form": ["resid_roll3", "resid_roll8"],
    "splits": [f"{n}_{m}_delta" for m in ("adj", "td") for n in SPLITS],
    "h2h": ["h2h_delta", "h2h_games"],
    "circ_sim": ["perf_vs_circ"],
}


def _roll_by(df, by, c, n, minp):
    """Rolling mean of the previous n rows within each group (current row excluded). df must be time-sorted."""
    return df.groupby(by)[c].transform(lambda s: s.shift(1).rolling(n, min_periods=minp).mean())


def _prior_mean_n(x, keys):
    """Mean and count of each group's PREVIOUS games (current game excluded; NaN upcoming rows ignored)."""
    ok = x.notna().astype(float)
    v = x.fillna(0.0)
    s = v.groupby(keys).cumsum() - v
    n = ok.groupby(keys).cumsum() - ok
    return s / n.where(n > 0), n


# ---------------------------------------------------------------- 1. who the opponent is

def add_opponent_profile(df, sched):
    """Defense-quality features for the opponent, all rolled over its previous games."""
    # what each defense gave up per game: the opposing offense's yards / sacks taken
    have = [c for c in ("passing_yards", "rushing_yards", "sacks_suffered") if c in df.columns]
    g = df.groupby(["opp", "season", "week"], as_index=False)[have].sum(min_count=1)
    g = g.rename(columns={"passing_yards": "pass_allowed", "rushing_yards": "rush_allowed", "sacks_suffered": "sacks_got"})
    g = g.sort_values(["opp", "season", "week"]).reset_index(drop=True)
    new = []
    for src, name in [("pass_allowed", "opp_pass_yds_roll8"), ("rush_allowed", "opp_rush_yds_roll8"),
                      ("sacks_got", "opp_sacks_roll8")]:
        if src in g.columns:
            g[name] = _roll_by(g, "opp", src, 8, 3)
            new.append(name)
    df = df.merge(g[["opp", "season", "week"] + new], on=["opp", "season", "week"], how="left")
    for name in ("opp_pass_yds_roll8", "opp_rush_yds_roll8", "opp_sacks_roll8"):
        if name not in df.columns:
            df[name] = np.nan

    # points each defense gave up (from the schedule, so the upcoming week exists as a NaN row)
    reg = sched[sched.game_type == "REG"] if "game_type" in sched.columns else sched
    h = reg[["season", "week", "home_team", "away_score"]].set_axis(["season", "week", "opp", "pa"], axis=1)
    a = reg[["season", "week", "away_team", "home_score"]].set_axis(["season", "week", "opp", "pa"], axis=1)
    pa = pd.concat([h, a]).sort_values(["opp", "season", "week"]).reset_index(drop=True)
    pa["opp_pa_roll8"] = _roll_by(pa, "opp", "pa", 8, 3)
    df = df.merge(pa[["opp", "season", "week", "opp_pa_roll8"]].drop_duplicates(["opp", "season", "week"]),
                  on=["opp", "season", "week"], how="left")

    # does this defense play differently in THIS circumstance? (points allowed to the position's top-3 slots in
    # the defense's previous games at the same venue role, and under the same roof type, minus its overall level)
    s = (
        df[df.slot <= 3]
        .groupby(["opp", "position", "season", "week"], as_index=False)
        .agg(allowed=(TARGET, "mean"), off_home=("is_home", "first"), off_dome=("is_dome", "first"))
    )
    s["opp_home"] = 1 - s.off_home
    s = s.sort_values(["opp", "position", "season", "week"]).reset_index(drop=True)
    s["same_venue"] = _roll_by(s, ["opp", "position", "opp_home"], "allowed", 6, 2)
    s["same_roof"] = _roll_by(s, ["opp", "position", "off_dome"], "allowed", 6, 2)
    df = df.merge(s[["opp", "position", "season", "week", "same_venue", "same_roof"]],
                  on=["opp", "position", "season", "week"], how="left")
    df["opp_venue_gap"] = df.same_venue - df.opp_pos_allowed
    df["opp_roof_gap"] = df.same_roof - df.opp_pos_allowed
    return df.drop(columns=["same_venue", "same_roof"])


# ---------------------------------------------------------------- 2. opponent-adjusted form

def add_adjusted_form(df):
    """resid = points minus what the opponent normally allows to a player in his slot (known pre-game)."""
    df = df.sort_values(KEY).reset_index(drop=True)
    df["resid"] = df[TARGET] - df.opp_slot_allowed
    df["resid_roll3"] = roll(df, "resid", 3)
    df["resid_roll8"] = roll(df, "resid", 8)
    return df


# ---------------------------------------------------------------- 3. player splits (opponent-adjusted)

def add_split_features(df):
    """For each cell: the player's prior average in this kind of game minus his overall prior average,
    shrunk toward 0 by n / (n + k). 'adj' uses points over what the opponent normally allows, so a home
    split can't be a soft-schedule artifact; 'td' is raw TDs per game."""
    df = df.sort_values(KEY).reset_index(drop=True)
    td = (col(df, "rushing_tds") + col(df, "receiving_tds") + col(df, "passing_tds")).where(df[TARGET].notna())
    for m, x in {"adj": df["resid"], "td": td}.items():
        overall, _ = _prior_mean_n(x, [df.player_id])
        for name, cols in SPLITS.items():
            cell, n = _prior_mean_n(x, [df.player_id] + [df[c] for c in cols])
            df[f"{name}_{m}_delta"] = (cell - overall) * n / (n + SPLIT_SHRINK[len(cols)])
    return df


# ---------------------------------------------------------------- 4. head to head

def add_head_to_head(df):
    """The player's prior average resid against this exact opponent vs his overall, shrunk hard (1-2 games a year)."""
    df = df.sort_values(KEY).reset_index(drop=True)
    overall, _ = _prior_mean_n(df["resid"], [df.player_id])
    cell, n = _prior_mean_n(df["resid"], [df.player_id, df.opp])
    df["h2h_delta"] = (cell - overall) * n / (n + H2H_SHRINK)
    df["h2h_games"] = n
    return df


# ---------------------------------------------------------------- 5. similar circumstances (pooled)

def add_circumstance_similarity(df):
    """For every player-game: among the PRIOR games of players at the same position, find the k most
    similar in circumstance and average how far those players finished above their own recent baseline."""
    from sklearn.neighbors import NearestNeighbors

    df = df.sort_values(KEY).reset_index(drop=True)
    df["opp_strength"] = df.groupby(["season", "week", "position"])["opp_pos_allowed"].rank(pct=True)
    dome = df.is_dome == 1
    X = pd.DataFrame({
        "is_home": df.is_home, "is_dome": df.is_dome, "opp_strength": df.opp_strength,
        "exp_margin": df.exp_margin, "implied_total": df.implied_total,
        "wind": df.wind.where(~dome, 0.0).fillna(8.0), "temp": df.temp.where(~dome, 70.0).fillna(60.0),
    })[list(CIRC_SCALE)]
    M = (X / pd.Series(CIRC_SCALE)).to_numpy(float)
    base = df.pts_roll8.to_numpy(float)
    y = df[TARGET].to_numpy(float) - base
    t = (df.season * 100 + df.week).to_numpy()
    valid = ~np.isnan(M).any(axis=1)
    usable = valid & ~np.isnan(y) & (base >= CIRC_MIN_BASE)
    out = np.full(len(df), np.nan)
    for pos in df.position.unique():
        ip = (df.position == pos).to_numpy()
        for tt in np.unique(t[ip]):
            q = np.flatnonzero(ip & (t == tt) & valid)
            prior = np.flatnonzero(ip & (t < tt) & usable)
            if len(q) == 0 or len(prior) < CIRC_MIN_PREV:
                continue
            nn = NearestNeighbors(n_neighbors=min(CIRC_K, len(prior))).fit(M[prior])
            idx = nn.kneighbors(M[q], return_distance=False)
            out[q] = y[prior][idx].mean(axis=1)
    df["perf_vs_circ"] = out
    return df.drop(columns=["opp_strength"])


# ---------------------------------------------------------------- entry point

def add_matchup_features(df, sched):
    """Returns (df with the new columns, list of enabled feature names). Every group is computed so that
    experiment.py can compare them; ENABLE only decides which ones go into the model."""
    df = add_opponent_profile(df, sched)
    df = add_adjusted_form(df)
    df = add_split_features(df)
    df = add_head_to_head(df)
    df = add_circumstance_similarity(df)
    feats = [f for g, on in ENABLE.items() if on for f in GROUPS[g]]
    return df, feats