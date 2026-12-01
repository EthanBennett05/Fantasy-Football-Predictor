import os
import re
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

LINEUP_POSITIONS = {"QB", "RB", "WR", "TE", "K", "D/ST", "DST", "FLEX", "RB/WR/TE", "OP"}

TEAM_ALIASES = {
    "cardinals": "ARI", "falcons": "ATL", "ravens": "BAL", "bills": "BUF",
    "panthers": "CAR", "bears": "CHI", "bengals": "CIN", "browns": "CLE",
    "cowboys": "DAL", "broncos": "DEN", "lions": "DET", "packers": "GB",
    "texans": "HOU", "colts": "IND", "jaguars": "JAX", "chiefs": "KC",
    "raiders": "LV", "chargers": "LAC", "rams": "LAR", "dolphins": "MIA",
    "vikings": "MIN", "patriots": "NE", "saints": "NO", "giants": "NYG",
    "jets": "NYJ", "eagles": "PHI", "steelers": "PIT", "49ers": "SF",
    "seahawks": "SEA", "buccaneers": "TB", "titans": "TEN", "commanders": "WAS"
}


def norm_name(name: str) -> str:
    """Normalize player name for consistent matching across datasets."""
    if not name:
        return ""
    name = str(name).lower().strip()
    name = re.sub(r"[.'’]", "", name)
    name = re.sub(r"\b(jr|sr|iii|ii|iv|v)\b", "", name)
    return " ".join(name.split())


def lineup_slots(counts):
    """Generate ordered list of required starting lineup slots."""
    slots = []
    for pos, count in counts.items():
        if pos in ["BE", "BENCH", "IR"]:
            continue
        if pos in ["RB/WR/TE", "FLEX"]:
            slots.extend(["RB/WR/TE"] * count)
        elif pos in ["OP", "SUPER_FLEX"]:
            slots.extend(["OP"] * count)
        else:
            slots.extend([pos] * count)
    return slots


def attach_predictions(roster, df):
    """Merge model prediction DataFrame with ESPN roster, including D/ST team matching fallback."""
    if roster is None or roster.empty:
        res = roster.copy() if isinstance(roster, pd.DataFrame) else pd.DataFrame()
        if "predicted_pts" not in res.columns:
            res["predicted_pts"] = pd.Series(dtype="float64")
        return res

    rp = roster.copy()
    if "norm_name" not in rp.columns:
        rp["norm_name"] = rp["espn_name"].apply(norm_name)
    df_norm = df.copy()
    if "norm_name" not in df_norm.columns:
        df_norm["norm_name"] = df_norm["player_display_name"].apply(norm_name)

    overlap_cols = [c for c in df_norm.columns if c in rp.columns and c != "norm_name"]
    df_norm_clean = df_norm.drop(columns=overlap_cols)

    merged = rp.merge(df_norm_clean, on="norm_name", how="left")

    # D/ST Fallback Matching: If name merge failed for defense, match via NFL Team code or Mascot
    dst_mask = merged["espn_pos"].isin(["D/ST", "DST"]) & (merged["predicted_pts"].isna() | (merged["predicted_pts"] == 0))
    if dst_mask.any():
        dst_df = df[df["position"].isin(["D/ST", "DST"])].copy()
        for idx in merged[dst_mask].index:
            espn_team_abbr = merged.loc[idx, "nfl_team"]
            espn_name_lower = str(merged.loc[idx, "espn_name"]).lower()

            match = dst_df[dst_df["team"] == espn_team_abbr]
            if match.empty:
                for mascot, abbr in TEAM_ALIASES.items():
                    if mascot in espn_name_lower:
                        match = dst_df[dst_df["team"] == abbr]
                        break

            if not match.empty:
                m_row = match.iloc[0]
                for col in dst_df.columns:
                    if col not in ["espn_name", "espn_pos", "lineup_slot", "nfl_team"]:
                        merged.loc[idx, col] = m_row[col]

    if "predicted_pts" not in merged.columns:
        merged["predicted_pts"] = pd.Series(dtype="float64")

    return merged


def scored_this_week(rp):
    """Extract actual scored points if game has completed or started."""
    if "actual_pts" in rp.columns:
        return rp["actual_pts"]
    if "points" in rp.columns:
        return rp["points"]
    return pd.Series([None] * len(rp), index=rp.index)


def best_lineup(rp, slots):
    """Calculate the highest projected starting lineup given league slot rules."""
    if rp is None or rp.empty:
        return 0.0, []
    available = rp.copy()
    available["sort_pts"] = available["predicted_pts"].fillna(0.0) if "predicted_pts" in available.columns else 0.0
    available = available.sort_values("sort_pts", ascending=False)

    used = set()
    lineup = []
    total = 0.0

    for slot in slots:
        match = None
        for idx, row in available.iterrows():
            if idx in used:
                continue
            pos = row.get("espn_pos", row.get("position", ""))
            if slot == "RB/WR/TE" and pos in ["RB", "WR", "TE"]:
                match = (idx, row)
                break
            elif slot == "OP" and pos in ["QB", "RB", "WR", "TE"]:
                match = (idx, row)
                break
            elif slot == pos or (slot == "D/ST" and pos in ["DST", "D/ST"]):
                match = (idx, row)
                break

        if match:
            idx, row = match
            used.add(idx)
            pts = row.get("predicted_pts", 0.0)
            if pd.isna(pts):
                pts = 0.0
            name = row.get("espn_name", row.get("player_display_name", "Unknown"))
            lineup.append((slot, name, float(pts)))
            total += float(pts)

    return total, lineup


def roster_rows(roster, df):
    """Return attached prediction rows and list of unmatched players."""
    rp = attach_predictions(roster, df)
    matched = rp[rp["predicted_pts"].notna() & (rp["predicted_pts"] > 0)]
    unmatched = list(set(roster["espn_name"]) - set(matched["espn_name"]))
    return rp, unmatched


def fetch_league_frames(league_id=None, year=None, espn_s2=None, swid=None):
    """Fetch ESPN fantasy league rosters, free agents, opponent rosters, and metadata using .env variables."""
    load_dotenv()

    league_id = league_id or os.getenv("LEAGUE_ID")
    year = year or int(os.getenv("YEAR", 2026))
    espn_s2 = espn_s2 or os.getenv("ESPN_S2", "")
    swid = swid or os.getenv("ESPN_SWID", "")

    if league_id is not None:
        league_id = int(league_id)

    try:
        from espn_api.football import League
        league = League(league_id=league_id, year=year, espn_s2=espn_s2, swid=swid)

        target_team_id = int(os.getenv("TEAM_ID", 3))
        my_team = next((t for t in league.teams if t.team_id == target_team_id), league.teams[0])
        team_name = my_team.team_name

        # This week's fantasy opponent (ESPN keeps your schedule as a list of Team objects, one per week)
        week = getattr(league, "current_week", None)
        opp_team = None
        try:
            sched = my_team.schedule
            if week and 1 <= week <= len(sched):
                opp_team = sched[week - 1]
        except Exception:
            opp_team = None
        if opp_team is None and week:  # fallback: look the matchup up in the box scores
            try:
                for bs in league.box_scores(week):
                    home, away = getattr(bs, "home_team", None), getattr(bs, "away_team", None)
                    if getattr(home, "team_id", None) == my_team.team_id:
                        opp_team = away
                    elif getattr(away, "team_id", None) == my_team.team_id:
                        opp_team = home
                    if opp_team is not None:
                        break
            except Exception:
                opp_team = None
        opp_name = getattr(opp_team, "team_name", None)
        opp_record = (f"{opp_team.wins}-{opp_team.losses}"
                      + (f"-{opp_team.ties}" if getattr(opp_team, "ties", 0) else "")) if opp_team is not None else None
        my_record = f"{my_team.wins}-{my_team.losses}" + (f"-{my_team.ties}" if getattr(my_team, "ties", 0) else "")

        raw_counts = getattr(league.settings, "position_slot_counts", {})
        counts = {k: v for k, v in raw_counts.items() if k not in ["BE", "BENCH", "IR"] and v > 0}
        if not counts:
            counts = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1, "K": 1, "D/ST": 1}

        roster_data = [{
            "espn_name": p.name,
            "espn_pos": p.position,
            "nfl_team": p.proTeam,
            "lineup_slot": p.lineupSlot,
            "points": getattr(p, "total_points", 0.0),
            "projected_points": getattr(p, "projected_total_points", 0.0),
        } for p in my_team.roster]
        roster_df = pd.DataFrame(roster_data)

        try:
            free_agents = league.free_agents(size=75)
            fa_data = [{
                "espn_name": p.name,
                "espn_pos": p.position,
                "nfl_team": p.proTeam,
                "points": getattr(p, "total_points", 0.0),
                "projected_points": getattr(p, "projected_total_points", 0.0),
                "percent_owned": getattr(p, "percent_owned", 0.0),
            } for p in free_agents]
            fa_df = pd.DataFrame(fa_data)
        except Exception:
            fa_df = pd.DataFrame(columns=["espn_name", "espn_pos", "nfl_team", "points", "projected_points", "percent_owned"])

        others_data = []
        for team in [t for t in league.teams if t.team_id != my_team.team_id]:
            for p in team.roster:
                others_data.append({
                    "team": team.team_name,
                    "espn_name": p.name,
                    "espn_pos": p.position,
                    "nfl_team": p.proTeam,
                    "lineup_slot": p.lineupSlot,
                    "points": getattr(p, "total_points", 0.0),
                    "projected_points": getattr(p, "projected_total_points", 0.0),
                })
        others_df = pd.DataFrame(others_data)

        return {
            "team_name": team_name,
            "fantasy_week": week,
            "my_record": my_record,
            "opponent_name": opp_name,
            "opponent_record": opp_record,
            "roster": roster_df,
            "fa": fa_df,
            "others": others_df,
            "counts": counts,
            "error": None
        }

    except Exception as e:
        print(f"ESPN API Connection Error: {e}")
        return {
            "team_name": "My ESPN Team",
            "fantasy_week": None,
            "my_record": None,
            "opponent_name": None,
            "opponent_record": None,
            "roster": pd.DataFrame(),
            "fa": pd.DataFrame(),
            "others": pd.DataFrame(),
            "counts": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1, "K": 1, "D/ST": 1},
            "error": str(e)
        }


def waiver_picks(fa, roster, slots):
    """Rank free agents by point gain added to your best projected lineup."""
    if fa is None or fa.empty:
        cols = ["espn_name", "espn_pos", "nfl_team", "opponent", "predicted_pts", "actual_pts",
                "lineup_gain", "would_bench", "p_boom", "p_bust", "offense_pct_roll3",
                "elevated_role", "depth", "injury_status", "percent_owned"]
        return pd.DataFrame(columns=cols)

    picks = fa.copy()
    base_total, base_starters = best_lineup(roster, slots)
    starter_names = {s[1] for s in base_starters}

    gains = []
    benched_players = []

    for _, cand in picks.iterrows():
        sim_roster = pd.concat([roster, pd.DataFrame([cand])], ignore_index=True)
        new_total, new_starters = best_lineup(sim_roster, slots)
        gain = round(new_total - base_total, 1)
        gains.append(gain if gain > 0 else 0.0)

        if gain > 0:
            new_starter_names = {s[1] for s in new_starters}
            replaced = starter_names - new_starter_names
            benched_players.append(", ".join(replaced) if replaced else "")
        else:
            benched_players.append("")

    picks["lineup_gain"] = gains
    picks["would_bench"] = benched_players

    sort_pts = picks["predicted_pts"].fillna(0.0) if "predicted_pts" in picks.columns else 0.0
    picks["sort_pts"] = sort_pts
    return picks.sort_values(["lineup_gain", "sort_pts"], ascending=[False, False])


def trade_suggestions(roster, others, slots, prot):
    """Evaluate 1-for-1 trade options across all other league teams."""
    if roster is None or roster.empty or others is None or others.empty:
        return pd.DataFrame()

    prot_keys = {norm_name(p) for p in prot}
    my_base_total, _ = best_lineup(roster, slots)

    trades = []
    for other_team_name, other_roster in others.groupby("team"):
        their_base_total, _ = best_lineup(other_roster, slots)

        for _, my_p in roster.iterrows():
            my_name = my_p.get("espn_name", my_p.get("player_display_name"))
            if norm_name(my_name) in prot_keys:
                continue

            for _, their_p in other_roster.iterrows():
                their_name = their_p.get("espn_name", their_p.get("player_display_name"))

                my_sim = roster[roster.norm_name != my_p.norm_name] if "norm_name" in roster.columns else roster[roster.espn_name != my_name]
                my_sim = pd.concat([my_sim, pd.DataFrame([their_p])], ignore_index=True)
                my_new_total, _ = best_lineup(my_sim, slots)
                my_gain = my_new_total - my_base_total

                if my_gain <= 0:
                    continue

                their_sim = other_roster[other_roster.norm_name != their_p.norm_name] if "norm_name" in other_roster.columns else other_roster[other_roster.espn_name != their_name]
                their_sim = pd.concat([their_sim, pd.DataFrame([my_p])], ignore_index=True)
                their_new_total, _ = best_lineup(their_sim, slots)
                their_change = their_new_total - their_base_total

                trades.append({
                    "team": other_team_name,
                    "get": their_name,
                    "get_pos": their_p.get("espn_pos", their_p.get("position", "")),
                    "get_pts": float(their_p.get("predicted_pts", 0.0) or 0.0),
                    "give": my_name,
                    "give_pos": my_p.get("espn_pos", my_p.get("position", "")),
                    "give_pts": float(my_p.get("predicted_pts", 0.0) or 0.0),
                    "my_gain": round(my_gain, 1),
                    "their_change": round(their_change, 1),
                })

    return pd.DataFrame(trades)


def best_per_target(trades_df, mutual_only=True):
    """Filter trades to show the optimal trade suggestion per target player."""
    if trades_df is None or trades_df.empty:
        return pd.DataFrame()

    df = trades_df.copy()
    if mutual_only:
        df = df[df["their_change"] >= 0]

    if df.empty:
        return pd.DataFrame()

    best = df.sort_values("my_gain", ascending=False).groupby(["team", "get"]).first().reset_index()
    return best.sort_values("my_gain", ascending=False)