import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Solana Arb Monitor", layout="wide")

# =========================
# HELPERS
# =========================
def safe_read_data(base_path_without_ext):
    csv_path = f"{base_path_without_ext}.csv"
    parquet_path = f"{base_path_without_ext}.parquet"

    if os.path.exists(csv_path):
        try:
            return pd.read_csv(csv_path)
        except Exception as e:
            st.warning(f"Could not read {csv_path}: {e}")

    if os.path.exists(parquet_path):
        try:
            return pd.read_parquet(parquet_path)
        except Exception as e:
            st.warning(f"Could not read {parquet_path}: {e}")

    return pd.DataFrame()

# =========================
# LOAD DATA
# =========================
watchlist = safe_read_data("data/route_watchlist")
confirmation_results = safe_read_data("data/confirmation_results")
confirmation_summary = safe_read_data("data/confirmation_summary")
trigger_candidates = safe_read_data("data/trigger_candidates")
paper_trades = safe_read_data("data/paper_trades")
paper_trade_summary = safe_read_data("data/paper_trade_summary")

# =========================
# HEADER
# =========================
st.title("Solana Arbitrage Monitoring Dashboard")
st.caption("Prototype monitor: watchlist → confirmation → trigger → paper trade")

# =========================
# PIPELINE HEALTH
# =========================
st.subheader("Pipeline Health")

col1, col2, col3, col4, col5, col6 = st.columns(6)

col1.metric("Watchlist Rows", len(watchlist))
col2.metric("Confirmation Results", len(confirmation_results))
col3.metric("Confirmation Summary", len(confirmation_summary))
col4.metric("Trigger Candidates", len(trigger_candidates))
col5.metric("Paper Trades", len(paper_trades))
col6.metric("Paper Trade Summary", len(paper_trade_summary))

st.divider()

# =========================
# CURRENT TRIGGERS
# =========================
st.subheader("Current Trigger Candidates")

if not trigger_candidates.empty:
    sort_col = "trigger_score" if "trigger_score" in trigger_candidates.columns else None
    if sort_col:
        trigger_candidates = trigger_candidates.sort_values(by=sort_col, ascending=False)

    st.dataframe(trigger_candidates, use_container_width=True)
else:
    st.info("No trigger candidates available yet.")

st.divider()

# =========================
# PAPER TRADE OVERALL SUMMARY
# =========================
st.subheader("Paper Trade Performance")

if not paper_trade_summary.empty and "summary_type" in paper_trade_summary.columns:
    overall = paper_trade_summary[paper_trade_summary["summary_type"] == "OVERALL"]

    if not overall.empty:
        row = overall.iloc[0]

        c1, c2, c3, c4, c5, c6 = st.columns(6)

        c1.metric("Paper Trades", int(row.get("paper_trade_count", 0)))
        c2.metric("Win Rate", f"{row.get('win_rate', 0):.2%}")
        c3.metric("Weak Win Rate", f"{row.get('weak_win_rate', 0):.2%}")
        c4.metric("Fail Rate", f"{row.get('fail_rate', 0):.2%}")
        c5.metric("False Trigger Rate", f"{row.get('false_trigger_rate', 0):.2%}")
        c6.metric("Avg Decay", f"{row.get('avg_decay_lamports', 0):.0f}")

        st.write("### Overall Summary")
        st.dataframe(overall, use_container_width=True)
    else:
        st.info("No overall paper trade summary yet.")
else:
    st.info("No paper trade summary available yet.")

st.divider()

# =========================
# ROUTE LEADERBOARD
# =========================
st.subheader("Route Family Leaderboard")

if not paper_trade_summary.empty and "summary_type" in paper_trade_summary.columns:
    route_rows = paper_trade_summary[paper_trade_summary["summary_type"] == "ROUTE"].copy()

    if not route_rows.empty:
        sort_cols = [c for c in ["win_rate", "paper_trade_count"] if c in route_rows.columns]
        if sort_cols:
            route_rows = route_rows.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))

        st.dataframe(route_rows, use_container_width=True)
    else:
        st.info("No route-level paper trade summary yet.")
else:
    st.info("No route-level paper trade summary yet.")

st.divider()

# =========================
# RECENT PAPER TRADES
# =========================
st.subheader("Recent Paper Trades")

if not paper_trades.empty:
    if "entry_timestamp_utc" in paper_trades.columns:
        recent = paper_trades.sort_values(by="entry_timestamp_utc", ascending=False).head(25)
    else:
        recent = paper_trades.head(25)

    st.dataframe(recent, use_container_width=True)
else:
    st.info("No paper trades recorded yet.")

st.divider()

# =========================
# RAW DATA EXPANDERS
# =========================
with st.expander("Show Confirmation Summary"):
    if not confirmation_summary.empty:
        st.dataframe(confirmation_summary, use_container_width=True)
    else:
        st.write("No confirmation summary data available.")

with st.expander("Show Watchlist"):
    if not watchlist.empty:
        st.dataframe(watchlist, use_container_width=True)
    else:
        st.write("No watchlist data available.")
