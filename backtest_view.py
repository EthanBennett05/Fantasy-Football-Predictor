"""Backtest Report tab for app.py. Reads data/backtest_log.parquet; only retrains when you press the button."""
import streamlit as st

from backtest import (biggest_misses, calibration_table, last_played_week, load_log, model_tag, pick_value,
                      played_weeks, range_coverage, report_text, risk_summary, run_weeks, summary, weekly_table)
from diagnostics import diagnostic_sections


def render_backtest_tab():
    season, _ = last_played_week()
    weeks = played_weeks(season)
    log = load_log()
    mine = log[log.bt_season == season] if not log.empty else log
    logged = sorted(int(w) for w in mine.bt_week.unique()) if not mine.empty else []

    st.caption(f"{season} season. Each week is predicted by a model trained only on earlier games, then compared with "
               "what happened. Results are saved, so only new weeks take time.")
    c1, c2, c3 = st.columns([1, 1, 2])
    first = c1.selectbox("From week", weeks, index=max(0, len(weeks) - 4), key="bt_from")
    last = c2.selectbox("To week", weeks, index=len(weeks) - 1, key="bt_to")
    refresh = c3.checkbox("Re-run weeks already saved", key="bt_refresh")
    picked = [w for w in weeks if first <= w <= last]

    if not mine.empty and "model_tag" in mine.columns:
        stale = sorted(int(w) for w in mine[mine.model_tag != model_tag()].bt_week.unique() if int(w) in picked)
        if stale:
            st.warning(f"Weeks {stale} were scored with older model code. Tick 're-run' to score them with the current "
                       "model (the report below mixes both until you do).")
    missing = [w for w in picked if w not in logged]
    if st.button(f"Run backtest ({len(missing)} new week(s))" if missing else "Update backtest"):
        with st.spinner("Retraining on earlier games for each week. This can take a few minutes..."):
            run_weeks(season, picked, refresh=refresh)
        st.rerun()

    res = mine[mine.bt_week.isin(picked)] if not mine.empty else mine
    if res.empty:
        st.info("No saved backtest for these weeks yet. Press the button above.")
        return

    st.subheader("Accuracy vs simple baselines")
    st.dataframe(summary(res), hide_index=True, use_container_width=True)
    st.caption("MAE = average points off (lower is better). 'roll8' = just use each player's last-8-game average.")

    wk = weekly_table(res)
    if not wk.empty:
        st.subheader("Week by week")
        st.line_chart(wk.set_index("week")[["model MAE", "roll8 MAE"]])
        st.dataframe(wk, hide_index=True, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Top picks vs hindsight")
        st.dataframe(pick_value(res), hide_index=True, use_container_width=True)
        st.caption("Average points scored by the model's top-N at each position, vs picking by recent average and vs a "
                   "perfect hindsight pick.")
    with right:
        st.subheader("Is the range honest?")
        st.dataframe(range_coverage(res), hide_index=True, use_container_width=True)
        st.caption("Floor/ceiling are the 15th/85th percentile: about 70% of players should land inside.")

    st.subheader("When the model says N points, what happens?")
    st.dataframe(calibration_table(res), hide_index=True, use_container_width=True)
    risk = risk_summary(res)
    if not risk.empty:
        st.subheader("Boom / bust odds")
        st.dataframe(risk, hide_index=True, use_container_width=True)
    with st.expander("Biggest misses"):
        st.dataframe(biggest_misses(res, 25), hide_index=True, use_container_width=True)

    with st.expander("Where could the model improve? (needs several weeks to mean anything)"):
        for title, t in diagnostic_sections(res):
            st.markdown(f"**{title}**")
            if t is None or t.empty:
                st.caption("Not enough data yet.")
            else:
                st.dataframe(t, hide_index=True, use_container_width=True)

    st.download_button("Download full report (paste it into a chat to get improvement ideas)",
                       report_text(res, f"BACKTEST {season} weeks {picked[0]}-{picked[-1]}  model version {model_tag()}"),
                       file_name="backtest_report.txt")