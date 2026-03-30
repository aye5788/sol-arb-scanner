import os
import pandas as pd
import numpy as np

WATCHLIST_PATH = "data/route_watchlist.parquet"


def fmt_num(x, decimals=2):
    if pd.isna(x):
        return "N/A"
    return f"{x:,.{decimals}f}"


def fmt_int(x):
    if pd.isna(x):
        return "N/A"
    return f"{int(round(x)):,}"


def fmt_pct(x):
    if pd.isna(x):
        return "N/A"
    return f"{x * 100:.1f}%"


def safe_get(row, col, default=np.nan):
    return row[col] if col in row.index else default


if not os.path.exists(WATCHLIST_PATH):
    raise FileNotFoundError(f"Missing file: {WATCHLIST_PATH}")

df = pd.read_parquet(WATCHLIST_PATH)

if df.empty:
    print("\nNo watchlist routes found.\n")
    raise SystemExit

# Sort for readability
tier_order = {"A": 0, "B": 1, "C": 2}
df["tier_sort"] = df["watchlist_tier"].map(tier_order).fillna(9)
df = df.sort_values(
    by=["tier_sort", "confidence_score_v2", "avg_net_estimated_lamports"],
    ascending=[True, False, False]
).drop(columns=["tier_sort"]).reset_index(drop=True)

print("\n" + "=" * 80)
print("SOL ARB ROUTE WATCHLIST")
print("=" * 80)

tier_counts = df["watchlist_tier"].value_counts().to_dict()
status_counts = df["candidate_status"].value_counts().to_dict()

print(f"\nTotal Watchlist Routes: {len(df)}")
print(f"Tier Counts: {tier_counts}")
print(f"Status Counts: {status_counts}")
print("\n" + "-" * 80)

current_tier = None

for i, row in df.iterrows():
    tier = safe_get(row, "watchlist_tier", "N/A")
    status = safe_get(row, "candidate_status", "N/A")

    if tier != current_tier:
        current_tier = tier
        print("\n" + "=" * 80)
        print(f"TIER {tier}")
        print("=" * 80)

    route = safe_get(row, "route_pair", "N/A")

    print(f"\n[{status}] {route}")
    print("-" * 80)

    print(
        f"Confidence: {fmt_num(safe_get(row, 'confidence_score_v2'))}   |   "
        f"Obs: {fmt_int(safe_get(row, 'obs_count'))}   |   "
        f"Recent 24h: {fmt_int(safe_get(row, 'recent_24h_obs_count'))}"
    )

    print(
        f"Survival: {fmt_pct(safe_get(row, 'survived_positive_rate'))}   |   "
        f"Net Positive: {fmt_pct(safe_get(row, 'net_positive_rate'))}"
    )

    print(
        f"Avg Net: {fmt_int(safe_get(row, 'avg_net_estimated_lamports'))} lamports   |   "
        f"Max Net: {fmt_int(safe_get(row, 'max_net_estimated_lamports'))} lamports"
    )

    print(
        f"Best Size: {fmt_num(safe_get(row, 'best_size_sol'), 2)} SOL   |   "
        f"Sizes Tested: {fmt_int(safe_get(row, 'sizes_tested_count'))}   |   "
        f"Size Robustness: {fmt_num(safe_get(row, 'size_robustness_score'), 2)}"
    )

    print(
        f"Std Net: {fmt_int(safe_get(row, 'std_net_estimated_lamports'))}   |   "
        f"CV: {fmt_num(safe_get(row, 'cv_net_estimated'), 3)}   |   "
        f"Avg Decay: {fmt_int(safe_get(row, 'avg_decay_lamports'))}"
    )

    print(
        f"Hours Since Seen: {fmt_num(safe_get(row, 'hours_since_last_seen'), 2)}   |   "
        f"Trend Delta: {fmt_int(safe_get(row, 'net_trend_delta'))}"
    )

print("\n" + "=" * 80)
print("END WATCHLIST")
print("=" * 80 + "\n")
