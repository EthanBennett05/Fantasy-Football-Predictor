"""Predict past weeks as if they hadn't happened, compare with what really happened, and keep a log.

  python backtest.py                     # the most recent played week
  python backtest.py 2026 7              # one specific week
  python backtest.py 2026 4-7            # weeks 4 through 7 (more games = a more trustworthy comparison)
  python backtest.py 2026 all            # every played week of the season
  python backtest.py 2026 4-7 --refresh  # re-run weeks even if they are already logged
  python backtest.py 2026 4-7 --no-diagnostics

Models are retrained for each week using ONLY earlier games (saved in models_backtest/, so your real models are
untouched). Injury statuses come from data/injuries.parquet, which only covers the latest season; weeks outside it
are treated as "everyone active".

Every run is saved to data/backtest_log.parquet: one row per player-week with the projection, the range, the
boom/bust odds, the real result and every feature the model saw. A week is only re-run when the model code
(train/matchups/outliers/kdst/similarity/ensemble/predict .py or tuned.json) changed since it was logged, so the
slow retraining happens once per week per model version. The full report is also written to
data/backtest_report.txt: paste it into a chat to get help improving the model.
"""
import contextlib
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from predict import predict
from train import MODEL_POSITIONS, TOP_N

LOG_PATH = Path("data/backtest_log.parquet")
REPORT_PATH = Path("data/backtest_report.txt")
CODE_FILES = ["train.py", "matchups.py", "outliers.py", "kdst.py", "similarity.py", "ensemble.py",
              "predict.py", "tuned.json"]
ALL_POS = MODEL_POSITIONS + ["K", "DST"]
PICKS = {"QB": 12, "RB": 24, "WR": 30, "TE": 12, "K": 12, "DST": 12}  # how many of a position a league realistically starts


# ---------------------------------------------------------------- weeks and the log

def last_played_week():
    s = pd.read_parquet("data/player_stats.parquet", columns=["season", "week"])
    last = s.sort_values(["season", "week"]).iloc[-1]
    return int(last.season), int(last.week)


def played_weeks(season):
    s = pd.read_parquet("data/player_stats.parquet", columns=["season", "week"])
    return sorted(int(w) for w in s[s.season == season].week.unique())


def model_tag():
    """Fingerprint of the model code, so a logged week is only trusted while the model is unchanged."""
    h = hashlib.md5()
    for f in CODE_FILES:
        p = Path(f)
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:10]


def load_log():
    return pd.read_parquet(LOG_PATH) if LOG_PATH.exists() else pd.DataFrame()


def _save_log(log):
    LOG_PATH.parent.mkdir(exist_ok=True)
    log = log.copy()
    for c in log.columns:  # mixed object columns (depth, injury_status, range...) can't be written as parquet
        if not pd.api.types.is_numeric_dtype(log[c]):
            log[c] = log[c].astype("string")
    log.to_parquet(LOG_PATH)


def run_weeks(season, weeks, refresh=False):
    """Returns the logged rows for these weeks, running (and logging) any that are missing or out of date."""
    tag = model_tag()
    log = load_log()
    current = set()
    if not log.empty and not refresh and "model_tag" in log.columns:
        ok = log[log.model_tag == tag]
        current = set(zip(ok.bt_season.astype(int), ok.bt_week.astype(int)))
    new = []
    for w in weeks:
        if (season, int(w)) in current:
            continue
        print(f"  retraining and predicting {season} week {w}...", flush=True)
        with contextlib.redirect_stdout(io.StringIO()):  # hide the per-week retraining logs
            res = predict(as_of=(season, int(w)))[0]
        res = res.drop(columns=[c for c in res.columns if c.endswith("_drivers")])
        new.append(res.assign(bt_season=season, bt_week=int(w), model_tag=tag))
    if new:
        add = pd.concat(new, ignore_index=True)
        if not log.empty:
            redone = set(zip(add.bt_season, add.bt_week))
            log = log[np.array([k not in redone for k in zip(log.bt_season, log.bt_week)])]
        log = pd.concat([log, add], ignore_index=True)
        _save_log(log)
    if log.empty:
        return log
    return log[(log.bt_season == season) & log.bt_week.isin([int(w) for w in weeks])].reset_index(drop=True)


# ---------------------------------------------------------------- metrics

def _scored(res):
    """Players who have a projection and actually played."""
    return res[res.actual_pts.notna() & (res.predicted_pts > 0)]


def summary(res):
    """Model vs simple baselines on players who actually played (lower MAE is better)."""
    r = res[res.actual_pts.notna() & res.pts_roll3.notna() & (res.predicted_pts > 0)].copy()
    rows = []
    for pos in MODEL_POSITIONS + ["K", "DST", "ALL"]:
        v = r if pos == "ALL" else r[r.position == pos]
        if v.empty:
            continue
        err = lambda c: float((v.actual_pts - v[c]).abs().mean())
        row = {"position": pos, "players": len(v), "model MAE": err("predicted_pts"),
               "roll3 MAE": err("pts_roll3"), "roll8 MAE": err("pts_roll8"), "ewm MAE": err("pts_ewm"),
               "model bias": float((v.predicted_pts - v.actual_pts).mean())}
        if pos != "ALL":
            ranks = {"model": [], "roll8": []}
            keys = [c for c in ["bt_season", "bt_week"] if c in v.columns]
            groups = [g for _, g in v.groupby(keys)] if keys else [v]
            for w in groups:
                w = w.nlargest(TOP_N[pos], "pts_roll8")
                if len(w) >= 8 and w.predicted_pts.nunique() > 1:
                    ranks["model"].append(spearmanr(w.actual_pts, w.predicted_pts)[0])
                    ranks["roll8"].append(spearmanr(w.actual_pts, w.pts_roll8)[0])
            row["model rank corr"] = float(np.nanmean(ranks["model"])) if ranks["model"] else np.nan
            row["roll8 rank corr"] = float(np.nanmean(ranks["roll8"])) if ranks["roll8"] else np.nan
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def weekly_table(res):
    """One row per week: is the model consistently ahead of 'just use the last 8 games', or only in some weeks?"""
    r = _scored(res)
    r = r[r.pts_roll8.notna()]
    rows = []
    for (s, w), g in r.groupby(["bt_season", "bt_week"]):
        m, b = (g.actual_pts - g.predicted_pts).abs().mean(), (g.actual_pts - g.pts_roll8).abs().mean()
        rows.append({"season": int(s), "week": int(w), "players": len(g), "model MAE": m, "roll8 MAE": b,
                     "model - roll8": m - b, "model bias": (g.predicted_pts - g.actual_pts).mean()})
    return pd.DataFrame(rows).round(3)


def pick_value(res):
    """The question a manager actually asks: of the players I'd start, how many points did the model's top picks
    score compared with picking by recent average, and with a perfect hindsight pick?"""
    r = _scored(res)
    r = r[r.pts_roll8.notna()]
    rows = []
    for pos in ALL_POS:
        v, k = r[r.position == pos], PICKS[pos]
        m, f, b = [], [], []
        for _, g in v.groupby(["bt_season", "bt_week"]):
            if len(g) < k:
                continue
            m.append(g.nlargest(k, "predicted_pts").actual_pts.mean())
            f.append(g.nlargest(k, "pts_roll8").actual_pts.mean())
            b.append(g.nlargest(k, "actual_pts").actual_pts.mean())
        if b:
            rows.append({"position": pos, "top N": k, "weeks": len(b), "model picks avg": np.mean(m),
                         "roll8 picks avg": np.mean(f), "hindsight best avg": np.mean(b),
                         "model % of best": np.mean(m) / np.mean(b) * 100})
    return pd.DataFrame(rows).round(2)


def range_coverage(res):
    """Floor/ceiling are the 15th/85th percentile, so about 70% inside, 15% below, 15% above if calibrated."""
    if "floor_pts" not in res.columns:
        return pd.DataFrame()
    r = _scored(res)
    r = r[r.floor_pts.notna() & r.ceiling_pts.notna()]
    rows = []
    for pos in MODEL_POSITIONS + ["ALL"]:
        v = r if pos == "ALL" else r[r.position == pos]
        if v.empty:
            continue
        below, above = (v.actual_pts < v.floor_pts), (v.actual_pts > v.ceiling_pts)
        rows.append({"position": pos, "players": len(v), "inside range %": (~below & ~above).mean() * 100,
                     "below floor %": below.mean() * 100, "above ceiling %": above.mean() * 100,
                     "target": "70 / 15 / 15"})
    return pd.DataFrame(rows).round(1)


def calibration_table(res, bins=(0, 5, 8, 11, 14, 17, 20, 25, 60)):
    """When the model says N points, what did players actually score? (actual - predicted > 0 = under-projected)"""
    r = _scored(res)
    if r.empty:
        return pd.DataFrame()
    b = pd.cut(r.predicted_pts, list(bins))
    t = r.groupby(b, observed=True).agg(players=("actual_pts", "size"), predicted=("predicted_pts", "mean"),
                                         actual=("actual_pts", "mean"))
    t["actual - predicted"] = t.actual - t.predicted
    t = t.round(2).reset_index().rename(columns={"predicted_pts": "projection bucket"})
    t["projection bucket"] = t["projection bucket"].astype(str)
    return t


def risk_summary(res):
    """Did the boom/bust probabilities line up with what happened?"""
    out = []
    for kind in ["boom", "bust"]:
        if f"p_{kind}" not in res.columns or f"actual_{kind}" not in res.columns:
            continue
        v = res[res[f"p_{kind}"].notna() & res[f"actual_{kind}"].notna()]
        if v.empty:
            continue
        top = v.nlargest(max(1, len(v) // 10), f"p_{kind}")
        out.append({
            "outcome": kind, "players scored": len(v),
            "avg predicted": round(float(v[f"p_{kind}"].mean()), 3),
            "actual rate": round(float(v[f"actual_{kind}"].mean()), 3),
            "top-decile predicted": round(float(top[f"p_{kind}"].mean()), 3),
            "top-decile actual": round(float(top[f"actual_{kind}"].mean()), 3),
            "events": int(v[f"actual_{kind}"].sum()),
        })
    return pd.DataFrame(out)


def biggest_misses(res, n=15):
    r = _scored(res).copy()
    r["error"] = (r.actual_pts - r.predicted_pts).round(1)
    cols = ["bt_week", "player_display_name", "position", "team", "opponent", "predicted_pts", "actual_pts", "error"]
    return r.reindex(r.error.abs().sort_values(ascending=False).index)[cols].head(n)


# ---------------------------------------------------------------- report

def report_sections(res, diagnostics=True):
    """[(title, DataFrame)] used by the command line, the report file and the app."""
    sections = [
        ("Accuracy (players who played)", summary(res)),
        ("Week by week (model - roll8 below 0 = model better that week)", weekly_table(res)),
        ("Top picks: points scored by the model's top N vs recent-average top N", pick_value(res)),
        ("Points range coverage", range_coverage(res)),
        ("Calibration by projection size", calibration_table(res)),
        ("Boom / bust calibration", risk_summary(res)),
        ("Biggest misses", biggest_misses(res)),
    ]
    if diagnostics:
        from diagnostics import diagnostic_sections
        sections += diagnostic_sections(res)
    return sections


def report_text(res, header="", diagnostics=True):
    pd.set_option("display.width", 220, "display.max_columns", 30)
    parts = [header] if header else []
    for title, t in report_sections(res, diagnostics):
        body = t.to_string(index=False) if t is not None and not t.empty else "(not enough data yet)"
        parts.append(f"\n=== {title} ===\n{body}")
    return "\n".join(parts)


if __name__ == "__main__":
    argv = sys.argv[1:]
    flags = {a for a in argv if a.startswith("--")}
    args = [a for a in argv if not a.startswith("--")]
    if not args:
        season, last = last_played_week()
        weeks = [last]
    else:
        season = int(args[0])
        if len(args) == 1:
            weeks = [played_weeks(season)[-1]]
        elif args[1] == "all":
            weeks = played_weeks(season)
        elif "-" in args[1]:
            a, b = args[1].split("-")
            weeks = list(range(int(a), int(b) + 1))
        else:
            weeks = [int(args[1])]
    print(f"Backtesting {season} week(s) {weeks} (each week retrains on earlier games only; logged weeks are reused)...")
    res = run_weeks(season, weeks, refresh="--refresh" in flags)
    if res.empty:
        sys.exit("No backtest rows were produced.")
    text = report_text(res, f"BACKTEST {season} weeks {weeks[0]}-{weeks[-1]}  model version {model_tag()}",
                       diagnostics="--no-diagnostics" not in flags)
    print(text)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(text)
    print(f"\n(report saved to {REPORT_PATH}, rows logged in {LOG_PATH})")