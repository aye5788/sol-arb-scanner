import os
import pandas as pd

# =========================
# CONFIG
# =========================
INPUT_PATH = "data/paper_trades.parquet"
OUTPUT_PARQUET = "data/paper_trade_summary.parquet"
OUTPUT_CSV = "data/paper_trade_summary.csv"

# =========================
# HELPERS
# =========================
def safe_read_parquet(path):
    if os.path.exists(path):
        return pd.read_parquet(path)
    return None

# =========================
# LOAD PAPER TRADES
# =========================
df = safe_read_parquet(INPUT_PATH)

if df is None or df.empty:
    raise FileNotFoundError("No paper trades available. Run paper_trade_candidates.py first.")

# =========================
# OVERALL SUMMARY
# =========================
total_trades = len(df)
win_rate = (df["paper_trade_result"] == "WIN").mean()
weak_win_rate = (df["paper_trade_result"] == "WEAK_WIN").mean()
fail_rate = (df["paper_trade_result"] == "FAIL").mean()
false_trigger_rate = (df["paper_trade_result"] == "FALSE_TRIGGER").mean()

overall_summary = pd.DataFrame([{
    "summary_type": "OVERALL",
    "paper_trade_count": total_trades,
    "win_rate": round(win_rate, 4),
    "weak_win_rate": round(weak_win_rate, 4),
    "fail_rate": round(fail_rate, 4),
    "false_trigger_rate": round(false_trigger_rate, 4),
    "avg_entry_net_lamports": round(df["entry_net_estimated_lamports"].mean(), 2),
    "avg_exit_net_lamports": round(df["exit_net_estimated_lamports"].mean(), 2),
    "avg_decay_lamports": round(df["decay_lamports"].mean(), 2),
    "median_decay_lamports": round(df["decay_lamports"].median(), 2),
    "avg_route_similarity_score": round(df["route_similarity_score"].mean(), 4),
}])

# =========================
# ROUTE-LEVEL SUMMARY
# =========================
route_summary = (
    df.groupby("route_pair", dropna=False)
    .agg(
        paper_trade_count=("paper_trade_id", "count"),
        win_rate=("paper_trade_result", lambda x: (x == "WIN").mean()),
        weak_win_rate=("paper_trade_result", lambda x: (x == "WEAK_WIN").mean()),
        fail_rate=("paper_trade_result", lambda x: (x == "FAIL").mean()),
        false_trigger_rate=("paper_trade_result", lambda x: (x == "FALSE_TRIGGER").mean()),
        avg_entry_net_lamports=("entry_net_estimated_lamports", "mean"),
        avg_exit_net_lamports=("exit_net_estimated_lamports", "mean"),
        avg_decay_lamports=("decay_lamports", "mean"),
        median_decay_lamports=("decay_lamports", "median"),
        avg_route_similarity_score=("route_similarity_score", "mean"),
        avg_entry_size_sol=("entry_size_sol", "mean"),
    )
    .reset_index()
)

for col in [
    "win_rate",
    "weak_win_rate",
    "fail_rate",
    "false_trigger_rate",
    "avg_entry_net_lamports",
    "avg_exit_net_lamports",
    "avg_decay_lamports",
    "median_decay_lamports",
    "avg_route_similarity_score",
    "avg_entry_size_sol",
]:
    route_summary[col] = route_summary[col].round(4)

route_summary["summary_type"] = "ROUTE"

# =========================
# COMBINE
# =========================
out_df = pd.concat([overall_summary, route_summary], ignore_index=True)

out_df.to_parquet(OUTPUT_PARQUET, index=False)
out_df.to_csv(OUTPUT_CSV, index=False)

print("\n=== PAPER TRADE SUMMARY BUILT ===")
print(f"Saved: {OUTPUT_PARQUET}")
print(f"Saved: {OUTPUT_CSV}")
print(f"Route rows: {len(route_summary)}")
