"""Two games built from real past weeks: Head to Head (with leaderboard) and a Wordle-style Guess the Player.

Everything heavy is built once per data file and shared by all visitors (cache_resource keyed on the
parquet's modified time, so a scheduled refresh is picked up automatically). The UI is a fragment, so
clicks in the game rerun only the game, not the rest of the app.
"""
import html
import random
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

import leaderboard

PATH = "data/player_stats.parquet"
TARGET = "fantasy_points_ppr"
POSITIONS = ["QB", "RB", "WR", "TE"]
TIERS = ["Bad", "Mediocre", "Good", "Outstanding"]
TRICK_RATE = 0.7
MAX_GUESSES = 6
AVG_CLOSE = 0.5          # season averages within this many points count as a match
STAT_LABELS = [("passing_yards", "pass yds"), ("passing_tds", "pass TD"), ("passing_interceptions", "INT"),
               ("carries", "carries"), ("rushing_yards", "rush yds"), ("rushing_tds", "rush TD"),
               ("targets", "targets"), ("receptions", "rec"), ("receiving_yards", "rec yds"),
               ("receiving_tds", "rec TD")]

_DIVS = {
    "AFC East": ["BUF", "MIA", "NE", "NYJ"],
    "AFC North": ["BAL", "CIN", "CLE", "PIT"],
    "AFC South": ["HOU", "IND", "JAX", "TEN"],
    "AFC West": ["DEN", "KC", "LAC", "LV"],
    "NFC East": ["DAL", "NYG", "PHI", "WAS"],
    "NFC North": ["CHI", "DET", "GB", "MIN"],
    "NFC South": ["ATL", "CAR", "NO", "TB"],
    "NFC West": ["ARI", "LA", "SEA", "SF"],
}
DIVISION = {t: d for d, ts in _DIVS.items() for t in ts}
TEAM_ALIAS = {"LAR": "LA", "STL": "LA", "OAK": "LV", "SD": "LAC", "WSH": "WAS", "JAC": "JAX"}


def norm_team(t):
    t = str(t)
    return TEAM_ALIAS.get(t, t)


# ------------------------------------------------------------ data (rebuilt only when the data file changes)

def build_pool(seasons=1, min_games=8):
    want = (["player_id", "player_display_name", "position", "team", "opponent_team", "season", "week", TARGET]
            + [c for c, _ in STAT_LABELS])
    have = set(pq.read_schema(PATH).names)
    s = pd.read_parquet(PATH, columns=[c for c in want if c in have])   # only the columns the game needs
    s = s[s.position.isin(POSITIONS) & s[TARGET].notna()]
    s = s[s.season >= s.season.max() - seasons + 1].copy()

    key = ["player_id", "season"]
    s = s[s.groupby(key)[TARGET].transform("count") >= min_games].copy()
    s["avg"] = s.groupby(key)[TARGET].transform("mean")
    s["game_pct"] = s.groupby(key)[TARGET].rank(pct=True)

    ps = s.drop_duplicates(key)[key + ["position", "avg"]].copy()
    ps["pct"] = ps.groupby(["season", "position"])["avg"].rank(pct=True)
    ps["tier_i"] = pd.cut(ps.pct, [0, .40, .75, .92, 1.0], labels=False, include_lowest=True)
    s = s.merge(ps[key + ["tier_i"]], on=key).dropna(subset=["tier_i"])

    s["pts"] = s[TARGET]
    s["name"] = s["player_display_name"]
    s["opp"] = s["opponent_team"] if "opponent_team" in s.columns else ""
    extra = [c for c, _ in STAT_LABELS if c in s.columns]
    base = ["player_id", "name", "position", "team", "opp", "season", "week", "pts", "avg", "game_pct", "tier_i"]
    return s[base + extra].reset_index(drop=True)


def _data_version():
    try:
        return Path(PATH).stat().st_mtime_ns
    except FileNotFoundError:
        return 0


def game_index():
    """Rebuilt automatically when the scheduled refresh replaces the parquet file."""
    return _build_index(_data_version())


@st.cache_resource(show_spinner="Loading game data...", max_entries=2)
def _build_index(version):
    """Precomputed lookup tables, so picking a round is a couple of random.choice() calls.
    Shared across visitors and read-only: never modify these dicts. `version` only keys the cache."""
    recs = build_pool().to_dict("records")
    weeks = {}
    for r in recs:
        w = weeks.setdefault((int(r["season"]), int(r["week"])), {"bad": {}, "great": {}, "mid": {}, "ord": {}})
        t, gp = int(r["tier_i"]), r["game_pct"]
        if gp <= .25:
            w["bad"].setdefault(t, []).append(r)      # a bad week for his own standards
        if gp >= .85:
            w["great"].setdefault(t, []).append(r)    # a huge week for his own standards
        if .4 <= gp <= .9:
            w["mid"].setdefault(t, []).append(r)
        if gp <= .6:
            w["ord"].setdefault(t, []).append(r)

    # Wordle lookups: a player's team / position / season average, per season (his last game that season)
    profiles, latest = {}, {}
    for r in sorted(recs, key=lambda r: (r["season"], r["week"])):
        p = {"team": r["team"], "position": r["position"], "avg": float(r["avg"])}
        profiles[(r["name"], int(r["season"]))] = p
        latest[r["name"]] = p

    return {
        "weeks": weeks,
        "keys": list(weeks),
        "guess": [r for r in recs if r["tier_i"] >= 2 and r["pts"] >= 12],
        "names": sorted({r["name"] for r in recs}),
        "profiles": profiles,
        "latest": latest,
    }


@st.cache_data(ttl=20)
def _board():
    return leaderboard.top_runs("versus")


# ------------------------------------------------------------ Head to Head

def new_round(idx):
    for _ in range(100):
        season, week = random.choice(idx["keys"])
        w = idx["weeks"][(season, week)]
        trick = random.random() < TRICK_RATE
        lo_t = random.randint(0, 2)
        hi_t = random.randint(lo_t + 1, 3)
        hi_pool = w["bad" if trick else "mid"].get(hi_t)
        lo_pool = w["great" if trick else "ord"].get(lo_t)
        if not hi_pool or not lo_pool:
            continue
        h, l = random.choice(hi_pool), random.choice(lo_pool)
        if h["player_id"] == l["player_id"]:
            continue
        if trick and l["pts"] <= h["pts"] + 1:
            continue
        if not trick and h["pts"] <= l["pts"] + 1:
            continue
        pair = [h, l]
        random.shuffle(pair)
        return {"a": pair[0], "b": pair[1], "trick": trick, "season": season, "week": week}
    return None


def _h2h_next():
    ss = st.session_state
    ss.g_round = new_round(game_index())
    ss.g_pick = None


def _h2h_new_run():
    ss = st.session_state
    ss.g_streak, ss.g_over, ss.g_saved = 0, False, False
    _h2h_next()


def _h2h_choose(side):
    ss, r = st.session_state, st.session_state.g_round
    winner = "a" if r["a"]["pts"] > r["b"]["pts"] else "b"
    ss.g_pick = side
    if side == winner:
        ss.g_streak += 1
        ss.g_best = max(ss.g_best, ss.g_streak)
    else:
        ss.g_over = True


def _h2h_save():
    ss = st.session_state
    if not ss.g_saved and ss.g_streak > 0:
        leaderboard.add_run("versus", ss.get("g_name", ""), ss.g_streak)
        ss.g_saved = True
        _board.clear()


def head_to_head():
    ss = st.session_state
    ss.setdefault("g_streak", 0)
    ss.setdefault("g_best", 0)
    ss.setdefault("g_over", False)
    ss.setdefault("g_saved", False)
    if "g_round" not in ss:
        _h2h_next()
    r, pick = ss.g_round, ss.get("g_pick")
    if r is None:
        st.info("Not enough data to build a round.")
        return

    m1, m2 = st.columns(2)
    m1.metric("Current run", ss.g_streak)
    m2.metric("Best run this session", ss.g_best)
    st.caption("Keep picking correctly. One wrong answer ends your run.")

    st.subheader(f"Who scored more in {r['season']} Week {r['week']}? (PPR)")
    for col, side in zip(st.columns(2), ("a", "b")):
        p = r[side]
        with col:
            st.markdown(f"### {p['name']}")
            st.caption(f"{p['position']} · {p['team']} vs {p['opp']} · season avg {p['avg']:.1f} pts/game")
            if pick is None:
                st.button(f"{p['name']} scored more", key=f"pick_{side}", on_click=_h2h_choose,
                          args=(side,), width="stretch")
            else:
                st.metric("Scored", f"{p['pts']:.1f}")
                top = p["game_pct"] >= .5
                share = (1 - p["game_pct"]) if top else p["game_pct"]
                st.caption(f"{TIERS[int(p['tier_i'])]} player · his {'top' if top else 'bottom'} "
                           f"{int(round(share * 100))}% week")

    if pick is not None:
        winner = "a" if r["a"]["pts"] > r["b"]["pts"] else "b"
        trick = " That was a trick question." if r["trick"] else ""
        if not ss.g_over:
            st.success("Correct!" + trick)
            st.button("Next matchup", on_click=_h2h_next)
        else:
            st.error(f"Nope, {r[winner]['name']} scored more.{trick}  Run over: **{ss.g_streak}** in a row.")
            if ss.g_streak > 0 and not ss.g_saved:
                st.text_input("Your name for the leaderboard", max_chars=20, key="g_name")
                st.button("Submit to leaderboard", on_click=_h2h_save)
            elif ss.g_saved:
                st.success("Saved to the leaderboard!")
            st.button("Start a new run", on_click=_h2h_new_run)

    st.subheader("🏆 Leaderboard")
    board = _board()
    if board.empty:
        st.caption("No runs yet. Be the first.")
    else:
        st.dataframe(board, hide_index=True, width="stretch")


# ------------------------------------------------------------ Guess the Player (Wordle style)

WORDLE_CSS = """
<style>
.wd{display:grid;grid-template-columns:2.2fr 1fr 1.5fr .8fr 1.4fr;gap:6px;margin-bottom:6px}
.wd div{padding:9px 6px;border-radius:8px;text-align:center;font-weight:600;color:#fff;font-size:.92rem}
.wd .hd{background:transparent;color:#9aa4b2;font-size:.72rem;text-transform:uppercase;letter-spacing:.04em}
.wd .nm{background:#1f2a3d;text-align:left;padding-left:12px}
.wd .ok{background:#2e7d32}
.wd .near{background:#c9a227;color:#1a1a1a}
.wd .no{background:#c62828}
</style>
"""


def _stat_line(row):
    parts = [f"{int(row[c])} {label}" for c, label in STAT_LABELS
             if c in row and pd.notna(row[c]) and row[c] != 0]
    return ", ".join(parts)


def _profile(name, season):
    idx = game_index()
    return idx["profiles"].get((name, int(season))) or idx["latest"][name]


def _conf(div):
    return div.split()[0] if div != "?" else "?"      # "AFC East" -> "AFC"


def _feedback(name, answer):
    """Compare a guessed player with the mystery player's game. Same season for both, so it is apples to apples.
    Team: green = same team, yellow = different team in the same division. Division: green = same,
    yellow = different division in the same conference."""
    g = _profile(name, answer["season"])
    gt, at = norm_team(g["team"]), norm_team(answer["team"])
    gd, ad = DIVISION.get(gt, "?"), DIVISION.get(at, "?")
    same_div = gd == ad and gd != "?"
    same_conf = _conf(gd) == _conf(ad) and gd != "?"
    diff = float(answer["avg"]) - g["avg"]
    fb = {
        "name": name, "team": gt, "div": gd, "pos": g["position"], "avg": g["avg"],
        "team_s": "ok" if gt == at else "near" if same_div else "no",
        "div_s": "ok" if same_div else "near" if same_conf else "no",
        "pos_s": "ok" if g["position"] == answer["position"] else "no",
        "avg_dir": "ok" if abs(diff) <= AVG_CLOSE else ("up" if diff > 0 else "down"),
    }
    if name == answer["name"]:   # a correct guess is all green, even if he changed teams mid-season
        fb.update(team_s="ok", div_s="ok", pos_s="ok", avg_dir="ok")
    return fb


def _tile(text, state):
    return f"<div class='{state}'>{html.escape(str(text))}</div>"


def _row_html(fb):
    avg_txt = {"ok": f"{fb['avg']:.1f} ✓", "up": f"{fb['avg']:.1f} ⬆", "down": f"{fb['avg']:.1f} ⬇"}[fb["avg_dir"]]
    return ("<div class='wd'>"
            f"<div class='nm'>{html.escape(fb['name'])}</div>"
            + _tile(fb["team"], fb["team_s"])
            + _tile(fb["div"], fb["div_s"])
            + _tile(fb["pos"], fb["pos_s"])               # delete this line and "Pos" in _board_html to drop position
            + _tile(avg_txt, "ok" if fb["avg_dir"] == "ok" else "no")
            + "</div>")


def _board_html(guesses):
    head = ("<div class='wd'><div class='hd'>Player</div><div class='hd'>Team</div><div class='hd'>Division</div>"
            "<div class='hd'>Pos</div><div class='hd'>Avg pts</div></div>")
    return WORDLE_CSS + head + "".join(_row_html(g) for g in guesses)


def _guess_next():
    ss = st.session_state
    ss.gu_round = random.choice(game_index()["guess"])
    ss.gu_guesses, ss.gu_done, ss.gu_msg, ss.gu_guess = [], None, "", None


def _guess_submit():
    ss = st.session_state
    name = ss.get("gu_guess")
    if not name:
        return
    ss.gu_msg = ""
    ss.gu_guesses.append(_feedback(name, ss.gu_round))
    if name == ss.gu_round["name"]:
        ss.gu_done = "won"
        ss.gu_score += MAX_GUESSES + 1 - len(ss.gu_guesses)
        ss.gu_rounds += 1
    elif len(ss.gu_guesses) >= MAX_GUESSES:
        ss.gu_done = "lost"
        ss.gu_rounds += 1
    ss.gu_guess = None


def guess_player():
    ss = st.session_state
    ss.setdefault("gu_score", 0)
    ss.setdefault("gu_rounds", 0)
    if "gu_round" not in ss or "gu_guesses" not in ss:
        _guess_next()
    r = ss.gu_round

    m1, m2 = st.columns(2)
    m1.metric("Points", ss.gu_score)
    m2.metric("Rounds played", ss.gu_rounds)

    st.subheader(f"Who had this game in {r['season']} Week {r['week']}?")
    st.markdown(f"### {r['pts']:.1f} PPR points")
    st.markdown(_stat_line(r))
    st.caption("Green = exact match, red = miss. Yellow = close: for Team, a different team in the same division; "
               "for Division, a different division in the same conference. In Avg pts, ⬆ means "
               "the mystery player's season average is higher than your guess, ⬇ means lower (✓ = within half a "
               f"point). Win in 1 guess for {MAX_GUESSES} points, down to 1 point for the last guess.")

    if ss.gu_guesses:
        st.markdown(_board_html(ss.gu_guesses), unsafe_allow_html=True)

    if ss.gu_done is None:
        left = MAX_GUESSES - len(ss.gu_guesses)
        guessed = {g["name"] for g in ss.gu_guesses}
        st.selectbox(f"Your guess ({left} left)", [n for n in game_index()["names"] if n not in guessed],
                     index=None, placeholder="Type a player name", key="gu_guess")
        st.button("Guess", on_click=_guess_submit, width="stretch")
    else:
        if ss.gu_done == "won":
            st.success(f"Yes, it was {r['name']}! +{MAX_GUESSES + 1 - len(ss.gu_guesses)} points")
        else:
            a = _profile(r["name"], r["season"])
            st.error(f"Out of guesses. It was {r['name']} ({norm_team(r['team'])}, "
                     f"{DIVISION.get(norm_team(r['team']), '?')}, {a['position']}, avg {a['avg']:.1f}).")
        st.button("Next player", on_click=_guess_next)


# ------------------------------------------------------------ entry point

@st.fragment
def render():
    mode = st.radio("Game mode", ["Head to Head", "Guess the Player"], horizontal=True,
                    label_visibility="collapsed")
    if mode == "Head to Head":
        head_to_head()
    else:
        guess_player()