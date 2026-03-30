import os
import pandas as pd

INPUT_CSV = "data/jupiter_quotes.csv"
OUTPUT_CSV = "data/route_summary.csv"
OUTPUT_PARQUET = "data/route_summary.parquet"

if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(f"{INPUT_CSV} not found")

df = pd.read_csv(INPUT_CSV)

df["recheck_route_pair"] = (
    df["recheck_forward_route_label"].astype(str)
    + " -> "
    + df["recheck_reverse_route_label"].astype(str)
)

summary = (
    df.groupby("recheck_route_pair")
    .agg(
        count=("recheck_route_pair", "count"),
        survived_positive_count=("survived_positive", "sum"),
        survived_positive_rate=("survived_positive", "mean"),
        net_positive_count=("net_estimated_positive", "sum"),
        net_positive_rate=("net_estimated_positive", "mean"),
        avg_test_size_sol=("test_size_sol", "mean"),
        avg_initial_profit_lamports=("initial_profit_lamports", "mean"),
        avg_initial_profit_pct=("initial_profit_pct", "mean"),
        avg_recheck_profit_lamports=("recheck_profit_lamports", "mean"),
        avg_recheck_profit_pct=("recheck_profit_pct", "mean"),
        avg_decay_lamports=("decay_lamports", "mean"),
        avg_decay_pct_points=("decay_pct_points", "mean"),
        avg_net_estimated_lamports=("net_estimated_lamports", "mean"),
        max_net_estimated_lamports=("net_estimated_lamports", "max"),
        avg_initial_forward_price_impact_pct=("initial_forward_price_impact_pct", "mean"),
        avg_initial_reverse_price_impact_pct=("initial_reverse_price_impact_pct", "mean"),
        avg_recheck_forward_price_impact_pct=("recheck_forward_price_impact_pct", "mean"),
        avg_recheck_reverse_price_impact_pct=("recheck_reverse_price_impact_pct", "mean"),
        avg_initial_forward_time_taken=("initial_forward_time_taken", "mean"),
        avg_initial_reverse_time_taken=("initial_reverse_time_taken", "mean"),
        avg_recheck_forward_time_taken=("recheck_forward_time_taken", "mean"),
        avg_recheck_reverse_time_taken=("recheck_reverse_time_taken", "mean"),
    )
    .reset_index()
)

summary["route_score"] = (
    summary["survived_positive_rate"] * 100
    + summary["net_positive_rate"] * 100
    + (summary["avg_net_estimated_lamports"] / 1000)
)

summary = summary.sort_values("route_score", ascending=False)

summary.to_csv(OUTPUT_CSV, index=False)
summary.to_parquet(OUTPUT_PARQUET, index=False)

print("Saved:")
print(f"- {OUTPUT_CSV}")
print(f"- {OUTPUT_PARQUET}")
print("\nTop routes:")
print(summary.head(15).to_string(index=False))
