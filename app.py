import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from backtest import last_played_week, played_weeks, risk_summary, summary
import espn_league
from predict import OUT_STATUSES, predict
import guessing_game

TEAM_FILE = Path("data/my_team.json")
META_FILE = Path("models/meta.json")
PROTECT_FILE = Path("data/untouchables.json")
DATA_FILE = Path("data/raw_stats.csv")  # Sentinel file used to gauge data freshness
DEFAULT_PROTECTED = ["Jahmyr Gibbs", "Trey McBride"]

NAMES = {
    "pts_roll3": "Avg points, last 3 games", "pts_roll8": "Avg points, last 8 games",
    "pts_ewm": "Recency-weighted avg points",
    "player_prod_share_roll3": "Share of team's fantasy production",
    "games_played": "Games of history", "weeks_since": "Weeks since last game",
    "exp_margin": "Vegas expected margin", "implied_total": "Vegas implied team points",
    "total_line": "Game total (over/under)", "is_home": "Home game", "is_dome": "Dome / closed roof",
    "rest": "Days of rest", "temp": "Temperature", "wind": "Wind", "slot": "Usage slot on team",
    "opp_slot_allowed": "Opp. pts allowed to this slot", "opp_pos_allowed": "Opp. pts allowed to position",
    "opp_s1": "Opp. pts allowed to #1", "opp_s2": "Opp. pts allowed to #2", "opp_s3": "Opp. pts allowed to #3",
    "targets_roll3": "Recent targets", "carries_roll3": "Recent carries",
    "attempts_roll3": "Recent pass attempts", "target_share_roll3": "Recent target share",
    "air_yards_share_roll3": "Recent air yards share", "offense_pct_roll3": "Snap share",
    "rz_targets_roll3": "Red-zone targets/game", "rz_carries_roll3": "Red-zone carries/game",
    "player_rz_opps_roll3": "Red-zone opportunities/game",
    "rz_context_score_roll3": "Matchup-adjusted red-zone score",
    "xfp_roll3": "Expected points from usage (recent)",
    "offense_yds_roll3": "Team offense yards/game", "offense_implied_roll3": "Team offense implied total",
    "def_perf_vs_similar": "Opponent defense vs similar offenses",
    "vac_targets": "Team targets vacated by absent teammates", "vac_carries": "Team carries vacated by absent teammates",
    "vac_attempts": "Team pass attempts vacated by absent teammates",
    "vac_targets_pos": "Targets vacated at this position", "vac_carries_pos": "Carries vacated at this position",
    "pts_std8": "Game-to-game volatility (std, last 8)", "pts_max8": "Best game, last 8",
    "boom_rate_prior": "Player's past boom rate", "bust_rate_prior": "Player's past bust rate",
    "fg_att_roll8": "Field goal attempts/game (last 8)", "pat_att_roll8": "Extra points/game (last 8)",
    "opp_implied": "Vegas implied points for the opponent", "pf_roll8": "Team points scored (last 8)",
    "off_yds_roll8": "Team offense yards (last 8)", "pa_roll8": "Points allowed (last 8)",
    "yds_allowed_roll8": "Yards allowed (last 8)", "sacks_roll8": "Sacks/game (last 8)",
    "takeaways_roll8": "Takeaways/game (last 8)", "opp_pf_roll8": "Opponent points scored (last 8)",
    "opp_off_yds_roll8": "Opponent offense yards (last 8)", "opp_to_roll8": "Opponent turnovers/game (last 8)",
    "opp_sacks_suffered_roll8": "Opponent sacks allowed/game (last 8)",
    "opp_fg_att_against_roll8": "FG attempts the opponent's defense allows",
    "opp_pa_roll8": "Opponent points allowed (last 8)",
    "team_qb_roll3": "Team QB recent fantasy pts", "opp_pct": "Opponent generosity to position (0-1)",
}
N_SLOTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 2}


def ensure_fresh_data():
    """Run data.py automatically using current python environment if data is missing or older than 12 hours."""
    twelve_hours_ago = time.time() - (12 * 3600)

    if not DATA_FILE.exists() or DATA_FILE.stat().st_mtime < twelve_hours_ago:
        with st.spinner("Fetching latest NFL stats and updating boxscores (running data.py)..."):
            try:
                subprocess.run([sys.executable, "data.py"], check=True)
                st.sidebar.success("NFL data refreshed!")
            except Exception as e:
                st.sidebar.error(f"Auto-update via data.py failed: {e}")


def load_team():
    return json.loads(TEAM_FILE.read_text()) if TEAM_FILE.exists() else []


def save_team(names):
    TEAM_FILE.parent.mkdir(exist_ok=True)
    TEAM_FILE.write_text(json.dumps(sorted(names)))


def load_protected():
    return json.loads(PROTECT_FILE.read_text()) if PROTECT_FILE.exists() else list(DEFAULT_PROTECTED)


def save_protected(names):
    PROTECT_FILE.parent.mkdir(exist_ok=True)
    PROTECT_FILE.write_text(json.dumps(sorted(names)))


def is_protected(name):
    keys = {espn_league.norm_name(n) for n in load_protected()}
    return espn_league.norm_name(name) in keys


@st.cache_data(ttl=3600, show_spinner="Building features and predictions (retrains if data changed)...")
def get_predictions(as_of=None):
    return predict(as_of=as_of)


def render_status_badge(status, elevated):
    badges = []
    status_str = str(status) if pd.notna(status) else "Active"
    if status_str in OUT_STATUSES:
        badges.append(f"🔴 **{status_str.upper()}**")
    elif status_str == "Questionable":
        badges.append("🟡 **QUESTIONABLE**")
    else:
        badges.append("🟢 **ACTIVE**")
    if elevated:
        badges.append("⬆️ **ELEVATED ROLE**")
    return " | ".join(badges)


def drivers_text(drivers):
    if not isinstance(drivers, list) or not drivers:
        return ""
    parts = []
    for f, v, c in drivers:
        arrow = "↑ raises" if c > 0 else "↓ lowers"
        val = "n/a" if pd.isna(v) else f"{v:.2f}"
        parts.append(f"{arrow}: {NAMES.get(f, f)} = {val}")
    return "  \n".join(parts)


def show_risk(r):
    if pd.isna(r.get("p_boom")):
        st.caption("Boom/bust odds are only calculated for players averaging 8+ points.")
        return
    peers = df[(df.position == r.position) & df.p_boom.notna()]
    c1, c2 = st.columns(2)
    c1.metric("Boom chance", f"{r.p_boom:.1%}", f"typical for {r.position}: {peers.p_boom.mean():.1%}",
              delta_color="off")
    c2.metric("Bust chance", f"{r.p_bust:.1%}", f"typical for {r.position}: {peers.p_bust.mean():.1%}",
              delta_color="off")
    if pd.notna(r.get("proj_boom")):
        s1, s2, s3 = st.columns(3)
        s1.metric("If it's a bust", f"{r.proj_bust:.1f} pts", f"{r.p_bust:.1%} chance", delta_color="off")
        s2.metric("Typical game", f"{r.proj_typical:.1f} pts", "neither boom nor bust", delta_color="off")
        s3.metric("If it's a boom", f"{r.proj_boom:.1f} pts", f"{r.p_boom:.1%} chance", delta_color="off")
        st.caption(f"Scenario points use how big booms and busts have been for similar players. Weighted by their "
                   f"odds, the three cases average back to the {r.predicted_pts} projection.")
    st.caption("Boom = at least 2 standard deviations and 8+ pts above the player's last-8 average. "
               "Bust = at least 1.5 standard deviations below and under half the average (injury exits excluded).")
    b, s = drivers_text(r.get("boom_drivers")), drivers_text(r.get("bust_drivers"))
    if b or s:
        d1, d2 = st.columns(2)
        d1.markdown("**What drives the boom odds**  \n" + b)
        d2.markdown("**What drives the bust odds**  \n" + s)


def show_actual(r):
    if "actual_pts" not in r.index:
        return
    if pd.isna(r.actual_pts):
        if r.get("game_final") == True:
            st.info("This game is over but no stats were recorded for this player (did not play).")
        return
    outcome = "boom" if r.get("actual_boom") == 1 else "bust" if r.get("actual_bust") == 1 else "normal range"
    miss = r.actual_pts - r.predicted_pts
    head = "Backtest result" if as_of else "Scored this week"
    st.success(f"**{head}: {r.actual_pts:.1f} vs {r.predicted_pts} projected ({miss:+.1f}).** Outcome: {outcome}.")


def show_kdst(r):
    st.markdown(f"**Matchup: {r.opponent}**")
    st.caption("Kickers and defenses are projected from the game environment (Vegas points, total, weather) and "
               "the team's and opponent's recent tendencies, scored with your league's rules.")
    d = r.get("kd_drivers")
    if isinstance(d, list) and d:
        t = pd.DataFrame([{"Factor": NAMES.get(f, f), "Value": round(v, 2), "Impact (pts)": c} for f, v, c in d])
        st.markdown(f"**Why {r.predicted_pts} pts?** The model starts at {r.c_base:.1f} (average for the position) "
                    "and the biggest factors adjust it (exact SHAP values; smaller ones are left out):")
        st.dataframe(t, hide_index=True, use_container_width=True)
        st.bar_chart(t.set_index("Factor")["Impact (pts)"])


def show_player(r, FEATURES, lg):
    st.markdown(render_status_badge(getattr(r, "injury_status", "Active"), getattr(r, "elevated_role", False)))
    show_actual(r)
    if r.position in ("K", "DST"):
        show_kdst(r)
        return

    depth_val = r.depth if pd.notna(r.depth) and str(r.depth).strip() not in ["", "<NA>"] else "n/a"
    slot_val = f"{r.position}{int(r.slot)}" if pd.notna(r.slot) else "n/a"
    st.markdown(f"**Depth chart:** {depth_val}  |  **Usage slot on team:** {slot_val}")

    raw_status = getattr(r, "injury_status", "Active")
    if str(raw_status) in OUT_STATUSES:
        st.error("This player is inactive for the upcoming game. Projected points are set to 0.0.")
        return

    st.markdown(
        f"**Matchup: {r.opponent}**: points the defense has allowed per game (last 8) "
        f"to each {r.position} slot"
    )
    rows = []
    for k in range(1, N_SLOTS.get(r.position, 2) + 1):
        is_this_player = pd.notna(r.slot) and k == int(r.slot)
        rows.append({
            "Slot": f"{r.position}{k}" + ("  ← this player" if is_this_player else ""),
            "Opp. allows": round(r[f"opp_s{k}"], 1) if pd.notna(r[f"opp_s{k}"]) else None,
            "League avg": round(lg.loc[r.position, f"opp_s{k}"], 1) if r.position in lg.index and pd.notna(lg.loc[r.position, f"opp_s{k}"]) else None,
            "Toughness rank (1 = toughest)": r.get(f"opp_s{k}_rank"),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    e = pd.DataFrame([
        {"Factor": NAMES.get(f, f), "Value": r[f], "Impact (pts)": r["c_" + f]}
        for f in FEATURES if f in r.index and "c_" + f in r.index
    ])
    if not e.empty:
        e = e.reindex(e["Impact (pts)"].abs().sort_values(ascending=False).index).head(8)
        st.markdown(
            f"**Why {r.predicted_pts} pts?** The model starts at {r.c_base:.1f} (average for the "
            f"position) and each factor adds or subtracts points (exact SHAP values):"
        )
        show = e.copy()
        show["Value"] = show["Value"].astype(float).round(2)
        show["Impact (pts)"] = show["Impact (pts)"].astype(float).round(2)
        st.dataframe(show, hide_index=True, use_container_width=True)
        st.bar_chart(e.set_index("Factor")["Impact (pts)"])

    st.markdown("**Boom / bust odds**")
    show_risk(r)


st.set_page_config(page_title="Fantasy Predictor", layout="wide")
st.markdown("""
<style>
[data-testid="stMetric"] {background:#131c2e; border:1px solid #22304a; border-radius:12px; padding:12px 16px;}
[data-testid="stMetricLabel"] p {font-size:0.8rem; letter-spacing:.04em; text-transform:uppercase; opacity:.75;}
button[data-baseweb="tab"] {font-weight:600;}
[data-testid="stExpander"] {border:1px solid #22304a; border-radius:10px;}
h1, h2, h3 {letter-spacing:-0.01em;}
</style>
""", unsafe_allow_html=True)
st.title("Fantasy Football Predictor")

if st.sidebar.button("Reload predictions"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("### Mode")
mode = st.sidebar.radio("Run as", ["Live (next week)", "Backtest (a past week)"], label_visibility="collapsed")
as_of = None
if mode.startswith("Backtest"):
    bt_season, _last = last_played_week()
    weeks = played_weeks(bt_season)[::-1]
    bt_week = st.sidebar.selectbox("Week to predict as if it hadn't happened", weeks, index=0)
    as_of = (bt_season, int(bt_week))
    st.sidebar.caption("Retrains on games before that week only, so it takes a bit the first time.")
else:
    ensure_fresh_data()

if not as_of:
    st.sidebar.markdown("### ESPN league")
    if "espn" not in st.session_state:
        with st.spinner("Auto-loading ESPN fantasy team..."):
            st.session_state["espn"] = espn_league.fetch_league_frames()

    espn = st.session_state.get("espn")
    if espn and not espn.get("error"):
        st.sidebar.caption(f"🟢 Connected: {espn['team_name']}")
        if st.sidebar.button("Refresh ESPN Data"):
            st.session_state.pop("espn", None)
            st.rerun()
    else:
        err_msg = espn.get("error") if espn else "Connection failed"
        st.sidebar.warning(f"🔴 ESPN Load Failed: {err_msg}")
        if st.sidebar.button("Retry ESPN Connection"):
            st.session_state.pop("espn", None)
            st.rerun()

df, season, week, FEATURES, lg = get_predictions(as_of)
caption = f"Predictions for {season} Week {week} (PPR)"
if as_of:
    caption = (f"BACKTEST: {season} Week {week} predicted using only earlier games; "
               "actual results are shown for comparison")
elif META_FILE.exists():
    tt = json.loads(META_FILE.read_text()).get("trained_through")
    if tt:
        caption += f" | models trained through {tt[0]} week {tt[1]}"
stamp_files = [DATA_FILE, Path("data/player_stats.parquet")]
mtimes = [f.stat().st_mtime for f in stamp_files if f.exists()]
if mtimes:
    updated = datetime.fromtimestamp(max(mtimes), ZoneInfo("America/Chicago"))
    caption += f" | data updated {updated:%b %d, %I:%M %p} CT"
st.caption(caption)

if "actual_pts" in df.columns and df.actual_pts.notna().sum() >= 5:
    with st.expander("How the model did this week (vs simple baselines)" if as_of
                     else "How the model is doing so far this week (players who have played)", expanded=bool(as_of)):
        st.dataframe(summary(df), hide_index=True, use_container_width=True)
        st.caption("MAE = average points off. A single week is noisy: use `python backtest.py 2026 4-7` for several.")
        risk = risk_summary(df)
        if not risk.empty:
            st.dataframe(risk, hide_index=True, use_container_width=True)

saved = load_team()
options = sorted(set(df.player_display_name) | set(saved))
tab_team, tab_match, tab_all, tab_risk, tab_injuries, tab_waiver, tab_trade, tab_guessing_game = st.tabs(
    ["My Team", "Matchup", "All Players", "Boom / Bust Watch", "Injury & Usage Shift Report", "Waiver Wire", "Trade Targets", "Guess Who?"]
)


def player_expanders(mine):
    for _, r in mine.sort_values("predicted_pts", ascending=False).iterrows():
        raw_status = r.get("injury_status")
        status_str = str(raw_status) if pd.notna(raw_status) else "Active"
        status_tag = f" [{status_str.upper()}]" if status_str != "Active" else ""
        elevated_tag = " ⬆️" if getattr(r, "elevated_role", False) else ""
        actual_tag = f" | scored {r.actual_pts:.1f}" if "actual_pts" in r.index and pd.notna(r.actual_pts) else ""
        lock = "🔒 " if is_protected(r.player_display_name) else ""
        label = f"{lock}{r.player_display_name} ({r.position}, {r.team} {r.opponent}): {r.predicted_pts} pts{actual_tag}{status_tag}{elevated_tag}"
        with st.expander(label):
            show_player(r, FEATURES, lg)


LINEUP_ORDER = {"QB": 0, "TQB": 0, "RB": 1, "WR": 2, "TE": 3, "RB/WR": 4, "WR/TE": 4, "RB/WR/TE": 4, "OP": 5,
                "K": 6, "D/ST": 7}


def lineup_table(lineup, info, lock=True):
    """One row per starter. `info` is a roster-with-predictions frame indexed by espn_name."""
    rows = []
    for slot, name, pts in sorted(lineup, key=lambda t: (LINEUP_ORDER.get(t[0], 9), -t[2])):
        r = info.loc[name]
        rows.append({"Slot": "FLEX" if slot == "RB/WR/TE" else slot,
                     "Player": ("🔒 " if lock and is_protected(name) else "") + name,
                     "Opp": r.get("opponent"), "Projected": round(pts, 1),
                     "Scored": round(float(r.get("scored")), 1) if pd.notna(r.get("scored")) else None,
                     "Boom %": round(float(r.get("p_boom")) * 100, 1) if pd.notna(r.get("p_boom")) else None,
                     "Bust %": round(float(r.get("p_bust")) * 100, 1) if pd.notna(r.get("p_bust")) else None,
                     "Status": r.get("injury_status"), "ESPN slot now": r.get("lineup_slot")})
    return pd.DataFrame(rows)


def _side(rp, slots):
    """Best lineup for one team: {(slot, n): row dict}, plus totals."""
    total, lineup = espn_league.best_lineup(rp, slots)
    info = rp.set_index("espn_name")
    seen, rows = {}, {}
    for slot, name, pts in lineup:
        seen[slot] = seen.get(slot, 0) + 1
        r = info.loc[name]
        status = str(r.get("injury_status")) if pd.notna(r.get("injury_status")) else "Active"
        flag = " 🔴" if status in OUT_STATUSES else " 🟡" if status == "Questionable" else ""
        scored = float(r.get("scored")) if pd.notna(r.get("scored")) else None
        rows[(slot, seen[slot])] = {"name": name + flag, "proj": round(pts, 1), "scored": scored}
    played = [v for v in rows.values() if v["scored"] is not None]
    return {"total": total, "rows": rows, "info": info, "started": {n for _, n, _ in lineup},
            "scored": sum(v["scored"] for v in played), "played": len(played), "n": len(rows)}


def _team_header(col, name, record, side, color):
    col.subheader(f":{color}[{name}]")
    if record:
        col.caption(f"Record {record}")
    m1, m2 = col.columns(2)
    m1.metric("Projected", f"{side['total']:.1f}")
    m2.metric("Scored so far", f"{side['scored']:.1f}", f"{side['played']} of {side['n']} played", delta_color="off")


def _bench(col, rp, side):
    with col.expander("Bench"):
        bench = rp[~rp.espn_name.isin(side["started"]) & rp.espn_pos.isin(espn_league.LINEUP_POSITIONS)]
        cols = [c for c in ["espn_name", "espn_pos", "opponent", "predicted_pts", "scored", "injury_status"] if c in bench.columns]
        st.dataframe(bench[cols].sort_values("predicted_pts", ascending=False, na_position="last")
                     .rename(columns={"espn_name": "Player", "espn_pos": "Pos", "opponent": "Opp",
                                      "predicted_pts": "Proj", "scored": "Scored", "injury_status": "Status"}),
                     hide_index=True, use_container_width=True)


def show_matchup(espn):
    """Side-by-side: your best projected lineup against this week's opponent, aligned slot by slot."""
    opp_name, week = espn.get("opponent_name"), espn.get("fantasy_week")
    if not opp_name:
        st.info("No opponent found for this week (bye week or the fantasy season is over).")
        return
    others = espn["others"]
    opp_roster = others[others["team"] == opp_name].reset_index(drop=True) if not others.empty else pd.DataFrame()
    if opp_roster.empty:
        st.warning(f"Your opponent is **{opp_name}**, but their roster could not be loaded.")
        return

    slots = espn_league.lineup_slots(espn["counts"])
    mine = espn_league.attach_predictions(espn["roster"], df)
    theirs = espn_league.attach_predictions(opp_roster, df)
    for rp in (mine, theirs):
        rp["scored"] = espn_league.scored_this_week(rp)
    me, them = _side(mine, slots), _side(theirs, slots)

    st.subheader(f"Week {week} matchup" if week else "This week's matchup")
    left, right = st.columns(2, gap="large")
    _team_header(left, espn["team_name"], espn.get("my_record"), me, "green")
    _team_header(right, opp_name, espn.get("opponent_record"), them, "orange")

    margin = me["total"] - them["total"]
    if abs(margin) < 0.05:
        st.info("Projected to be a dead heat.")
    elif margin > 0:
        st.success(f"You're projected to win by {margin:.1f} points.")
    else:
        st.warning(f"You're projected to trail by {-margin:.1f} points.")

    keys = sorted(set(me["rows"]) | set(them["rows"]), key=lambda k: (LINEUP_ORDER.get(k[0], 9), k[1]))
    blank = {"name": "", "proj": None, "scored": None}
    table = []
    for k in keys:
        a, b = me["rows"].get(k, blank), them["rows"].get(k, blank)
        table.append({"You": a["name"], "Proj ": a["proj"], "Scored ": a["scored"],
                      "Slot": "FLEX" if k[0] == "RB/WR/TE" else k[0],
                      "Scored": b["scored"], "Proj": b["proj"], "Opponent": b["name"]})
    def _winner(row):
        out = [""] * len(row)
        x, y = row["Proj "], row["Proj"]
        if pd.notna(x) and pd.notna(y) and x != y:
            out[list(row.index).index("Proj " if x > y else "Proj")] = "background-color: rgba(34,197,94,.28); font-weight: 600"
        return out

    styled = (pd.DataFrame(table).style.apply(_winner, axis=1)
              .format({c: "{:.1f}" for c in ("Proj ", "Scored ", "Scored", "Proj")}, na_rep=""))
    st.dataframe(styled, hide_index=True, use_container_width=True)
    st.caption("Each side shows its best projected lineup under your league's slots, so the comparison is "
               "apples to apples (your opponent may not actually start that lineup). 🔴 out, 🟡 questionable.")

    bl, br = st.columns(2, gap="large")
    _bench(bl, mine, me)
    _bench(br, theirs, them)


def show_espn_team(espn):
    roster, counts = espn["roster"], espn["counts"]
    slots = espn_league.lineup_slots(counts)
    rp = espn_league.attach_predictions(roster, df)
    rp["scored"] = espn_league.scored_this_week(rp)
    total, lineup = espn_league.best_lineup(rp, slots)
    info = rp.set_index("espn_name")
    st.subheader(f"{espn['team_name']}: best lineup this week ({total:.1f} projected pts)")
    st.dataframe(lineup_table(lineup, info), use_container_width=True, hide_index=True)
    got = [(n, float(info.loc[n, "scored"]), pts) for _, n, pts in lineup if pd.notna(info.loc[n, "scored"])]
    if got:
        scored_sum = sum(g[1] for g in got)
        remaining = sum(pts for _, n, pts in lineup if n not in {g[0] for g in got})
        st.caption(f"{len(got)} of {len(lineup)} starters have played: {scored_sum:.1f} pts scored so far, plus "
                   f"{remaining:.1f} projected from the rest = {scored_sum + remaining:.1f} expected this week.")

    started = {n for _, n, _ in lineup}
    bench = rp[~rp.espn_name.isin(started) & rp.espn_pos.isin(espn_league.LINEUP_POSITIONS)]
    if not bench.empty:
        st.markdown("**Bench**")
        bc = [c for c in ["espn_name", "espn_pos", "nfl_team", "opponent", "predicted_pts", "scored", "injury_status"] if c in bench.columns]
        st.dataframe(bench[bc].sort_values("predicted_pts", ascending=False, na_position="last"),
                     use_container_width=True, hide_index=True)

    mine, unmatched = espn_league.roster_rows(roster, df)
    inactive = mine[mine["injury_status"].isin(OUT_STATUSES)] if "injury_status" in mine.columns else pd.DataFrame()
    if not inactive.empty:
        st.warning("⚠️ **Roster Alert**: inactive players on your roster: " + ", ".join(inactive.player_display_name))
    st.markdown("**Why each player is projected the way he is**")
    player_expanders(mine)
    if unmatched:
        st.warning("No prediction this week (bye, no recent games, or name mismatch): " + ", ".join(sorted(unmatched)))


with tab_team:
    espn_data = None if as_of else st.session_state.get("espn")
    espn_active = espn_data and not espn_data.get("error")

    if espn_active:
        show_espn_team(espn_data)
    else:
        if not as_of:
            st.warning("⚠️ Could not connect to ESPN automatically. Using manual roster setup below.")

        picked = st.multiselect("Players on my team (type to search)", options=options, default=saved)
        if st.button("Save team"):
            save_team(picked)
            st.success(f"Saved {len(picked)} players")

        mine = df[df.player_display_name.isin(picked)].sort_values("predicted_pts", ascending=False)
        inactive_mine = mine[mine["injury_status"].isin(OUT_STATUSES)] if "injury_status" in mine.columns else pd.DataFrame()
        if not inactive_mine.empty:
            st.warning(
                f"⚠️ **Roster Alert**: You have {len(inactive_mine)} inactive player(s) on your roster: "
                + ", ".join(inactive_mine.player_display_name.tolist())
            )

        if mine.empty:
            st.info("Add players above to see their predictions.")

        player_expanders(mine)

        missing = sorted(set(picked) - set(df.player_display_name))
        if missing:
            st.warning("No prediction this week (bye, no recent games, or not in data): " + ", ".join(missing))


with tab_match:
    espn_data = st.session_state.get("espn")
    if as_of:
        st.info("The Matchup tab uses your live ESPN league, so it is hidden in backtest mode.")
    elif not espn_data or espn_data.get("error"):
        st.info("ESPN League is not connected. Check your .env credentials to view your matchup.")
    else:
        show_matchup(espn_data)


with tab_all:
    col1, col2 = st.columns([1, 2])
    with col1:
        pos = st.selectbox("Position", ["All", "QB", "RB", "WR", "TE", "K", "DST"])
    with col2:
        hide_out = st.checkbox("Hide inactive players (OUT/IR)", value=True)

    view = df if pos == "All" else df[df.position == pos]
    if hide_out and "injury_status" in view.columns:
        view = view[~view["injury_status"].isin(OUT_STATUSES)]
    view = view.copy()
    view["boom %"] = (view["p_boom"].astype(float) * 100).round(1)
    view["bust %"] = (view["p_bust"].astype(float) * 100).round(1)
    view["bust-case pts"] = view["floor_pts"].astype(float).round(1) if "floor_pts" in view.columns else None
    view["boom-case pts"] = view["ceiling_pts"].astype(float).round(1) if "ceiling_pts" in view.columns else None
    view["scored"] = view["actual_pts"].astype(float).round(1) if "actual_pts" in view.columns else None

    cols = ["player_display_name", "position", "team", "opponent", "depth", "injury_status",
            "elevated_role", "predicted_pts", "scored", "bust-case pts", "boom-case pts", "boom %", "bust %"]
    st.dataframe(view[[c for c in cols if c in view.columns]].head(50), use_container_width=True, hide_index=True)

with tab_risk:
    st.caption("Probabilities for players averaging 8+ points. Base rates are low (roughly 3-7% per game), "
               "so read these relative to the position's typical rate.")
    risk = df[df["p_boom"].notna() & ~df["injury_status"].isin(OUT_STATUSES)].copy()
    risk["boom %"] = (risk["p_boom"].astype(float) * 100).round(1)
    risk["bust %"] = (risk["p_bust"].astype(float) * 100).round(1)
    risk["boom-case pts"] = risk["ceiling_pts"].astype(float).round(1) if "ceiling_pts" in risk.columns else None
    risk["bust-case pts"] = risk["floor_pts"].astype(float).round(1) if "floor_pts" in risk.columns else None
    rc = [c for c in ["player_display_name", "position", "team", "opponent", "predicted_pts", "actual_pts"]
          if c in risk.columns]
    left, right = st.columns(2)
    with left:
        st.subheader("Highest boom chance")
        st.dataframe(risk.sort_values("p_boom", ascending=False)[rc + ["boom %", "boom-case pts"]].head(15),
                     use_container_width=True, hide_index=True)
    with right:
        st.subheader("Highest bust risk")
        st.dataframe(risk.sort_values("p_bust", ascending=False)[rc + ["bust %", "bust-case pts"]].head(15),
                     use_container_width=True, hide_index=True)

with tab_injuries:
    st.subheader("Players Ruled Out / Inactive")
    outs = df[df["injury_status"].isin(OUT_STATUSES)] if "injury_status" in df.columns else pd.DataFrame()
    if outs.empty:
        st.info("No major injuries reported for upcoming games.")
    else:
        st.dataframe(outs[["player_display_name", "position", "team", "opponent", "injury_status"]],
                     use_container_width=True, hide_index=True)

    st.subheader("Promoted Backups & Elevated Roles")
    elevated = df[df["elevated_role"].fillna(False).astype(bool)] if "elevated_role" in df.columns else pd.DataFrame()
    if elevated.empty:
        st.info("No backup volume re-allocations detected for this week.")
    else:
        ec = [c for c in ["player_display_name", "position", "team", "opponent", "predicted_pts",
                          "vac_targets_pos", "vac_carries_pos"] if c in elevated.columns]
        st.dataframe(elevated[ec].round(1), use_container_width=True, hide_index=True)

with tab_waiver:
    espn_data = st.session_state.get("espn")
    if as_of:
        st.info("The Waiver Wire uses your live ESPN league, so it is hidden in backtest mode.")
    elif not espn_data or espn_data.get("error"):
        st.info("ESPN League is not connected. Check your .env credentials to view waiver recommendations.")
    else:
        roster, fa, team_name, counts = espn_data["roster"], espn_data["fa"], espn_data["team_name"], espn_data["counts"]
        slots = espn_league.lineup_slots(counts)
        roster = espn_league.attach_predictions(roster, df)
        fa = espn_league.attach_predictions(fa, df)
        st.subheader("Free agents ranked by points added to your best lineup")
        picks = espn_league.waiver_picks(fa, roster, slots).copy()
        picks["boom %"] = (picks["p_boom"].astype(float) * 100).round(1) if "p_boom" in picks.columns else None
        picks["bust %"] = (picks["p_bust"].astype(float) * 100).round(1) if "p_bust" in picks.columns else None
        picks["snap share"] = (picks["offense_pct_roll3"].astype(float) * 100).round(0) if "offense_pct_roll3" in picks.columns else None
        show_cols = ["espn_name", "espn_pos", "nfl_team", "opponent", "predicted_pts", "actual_pts", "lineup_gain",
                     "would_bench", "boom %", "bust %", "elevated_role", "snap share", "depth",
                     "injury_status", "percent_owned"]
        out = picks[[c for c in show_cols if c in picks.columns]].rename(columns={
            "espn_name": "Player", "espn_pos": "Pos", "nfl_team": "Team", "predicted_pts": "Projected",
            "actual_pts": "Scored this week", "lineup_gain": "Lineup gain", "would_bench": "Would bench",
            "elevated_role": "Elevated role", "injury_status": "Status", "percent_owned": "% owned (ESPN)",
        })
        st.dataframe(out.round(1).head(40), use_container_width=True, hide_index=True)
        st.caption("'Lineup gain' is the change in your best projected lineup if you added the player "
                   "(flex slot included); 0 means he would not start this week.")

        no_proj = fa[fa["predicted_pts"].isna()] if "predicted_pts" in fa.columns else pd.DataFrame()
        if not no_proj.empty:
            with st.expander(f"{len(no_proj)} free agents with no projection (bye week, no recent games, or name mismatch)"):
                st.dataframe(no_proj[["espn_name", "espn_pos", "nfl_team", "percent_owned"]],
                             use_container_width=True, hide_index=True)

with tab_trade:
    espn_data = st.session_state.get("espn")
    if as_of:
        st.info("Trade Targets uses your live ESPN league, so it is hidden in backtest mode.")
    elif not espn_data or espn_data.get("error"):
        st.info("ESPN League is not connected. Check your .env credentials to view trade targets.")
    else:
        roster = espn_league.attach_predictions(espn_data["roster"], df)
        others = espn_league.attach_predictions(espn_data["others"], df)
        slots = espn_league.lineup_slots(espn_data["counts"])

        saved_prot = load_protected()
        names = sorted(set(roster.espn_name) | set(saved_prot))
        prot = st.multiselect("Never trade these players (carrying your team)", options=names, default=saved_prot)
        if st.button("Save protected list"):
            save_protected(prot)
            st.success(f"Saved {len(prot)} protected players")

        mutual = st.checkbox("Only trades that don't hurt the other team's lineup (more likely to be accepted)",
                             value=True)
        if st.button("Find trade targets"):
            with st.spinner("Trying every 1-for-1 swap with the other teams..."):
                st.session_state["trades"] = espn_league.trade_suggestions(roster, others, slots, prot)
        if "trades" in st.session_state:
            s = espn_league.best_per_target(st.session_state["trades"], mutual_only=mutual)
            if s.empty:
                st.info("No 1-for-1 swap improves your projected lineup under these filters.")
            else:
                st.dataframe(s.rename(columns={
                    "team": "Their team", "get": "You get", "get_pos": "Pos", "get_pts": "Their proj.",
                    "give": "You give", "give_pos": "Pos ", "give_pts": "Your proj.",
                    "my_gain": "Your lineup gain", "their_change": "Their lineup change",
                }).round(1), use_container_width=True, hide_index=True)
            st.caption("Every 1-for-1 swap is scored by how it changes each team's best projected lineup this "
                       "week (flex included). Protected players are never offered.")
with tab_guessing_game:
    guessing_game.render()