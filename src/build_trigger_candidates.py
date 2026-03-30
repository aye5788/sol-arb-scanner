import os
import pandas as pd
from datetime import datetime, timezone

# =========================
# CONFIG
# =========================
CONFIRMATION_SUMMARY_PATH = "data/confirmation_summary.parquet"
WATCHLIST_PATH = "data/route_watchlist.parquet"

OUTPUT_PARQUET = "data/trigger_candidates.parquet"
OUTPUT_CSV = "data/trigger_candidates.csv"

# Trigger rules (keep simple for prototype)
MIN_CONFIRMATION_PROBES = 1
MIN_CONFIRMATION_SUCCESS_RATE = 0.50
MIN_AVG_CONFIRMED_NET_LAMPORTS = 20_000
MIN_AVG_ROUTE_SIMILARITY = 0.30
MIN_EXACT_MATCH_RATE = 0.00
MAX_TRIGGERS_PER_RUN = 3

# =========================
# HELPERS
# =========================
def safe_read_parquet(path):
    if os.path.exists(path):
        return pd.read_parquet(path)
    return None

def determine_trigger_status(row):
    if (
        row["confirmation_probe_count"] >= MIN_CONFIRMATION_PROBES
        and row["confirmation_success_rate"] >= MIN_CONFIRMATION_SUCCESS_RATE
        and row["avg_confirmed_net_lamports"] >= MIN_AVG_CONFIRMED_NET_LAMPORTS
        and row["avg_route_similarity_score"] >= MIN_AVG_ROUTE_SIMILARITY
        and row["exact_route_match_rate"] >= MIN_EXACT_MATCH_RATE
    ):
        return "TRIGGER"
    return "HOLD"

def build_trigger_reason(row):
    reasons = []

    reasons.append(f"probes={int(row['confirmation_probe_count'])}")
    reasons.append(f"success_rate={row['confirmation_success_rate']:.2f}")
    reasons.append(f"avg_net={int(row['avg_confirmed_net_lamports'])}")
    reasons.append(f"avg_similarity={row['avg_route_similarity_score']:.2f}")
    reasons.append(f"exact_match_rate={row['exact_route_match_rate']:.2f}")

    return " | ".join(reasons)

# =========================
# LOAD INPUTS
# =========================
confirmation = safe_read_parquet(CONFIRMATION_SUMMARY_PATH)
watchlist = safe_read_parquet(WATCHLIST_PATH)

if confirmation is None or confirmation.empty:
    raise FileNotFoundError("No confirmation summary available. Run build_confirmation_summary.py first.")

if watchlist is None or watchlist.empty:
    raise FileNotFoundError("No route watchlist available. Run build_decision_features.py first.")

# =========================
# PREPARE BASE DATA
# =========================
watchlist_subset = watchlist.copy()

# Keep only useful columns if they exist
keep_cols = [
    "route_pair",
    "best_size_sol",
    "confidence_score_v2",
    "watchlist_tier",
    "candidate_status",
]
watchlist_subset = watchlist_subset[[c for c in keep_cols if c in watchlist_subset.columns]].copy()

# Merge confirmation summary with watchlist metadata
df = confirmation.merge(
    watchlist_subset,
    left_on="watched_route_pair",
    right_on="route_pair",
    how="left",
)

# Fill safe defaults
for col in [
    "confirmation_probe_count",
    "confirmation_success_rate",
    "avg_confirmed_net_lamports",
    "avg_route_similarity_score",
    "exact_route_match_rate",
]:
    if col not in df.columns:
        df[col] = 0

if "best_size_sol" not in df.columns:
    df["best_size_sol"] = 0.5

if "confidence_score_v2" not in df.columns:
    df["confidence_score_v2"] = 0.0

if "watchlist_tier" not in df.columns:
    df["watchlist_tier"] = "N/A"

if "candidate_status" not in df.columns:
    df["candidate_status"] = "N/A"

# =========================
# BUILD TRIGGERS
# =========================
df["trigger_status"] = df.apply(determine_trigger_status, axis=1)
df["trigger_reason"] = df.apply(build_trigger_reason, axis=1)
df["trigger_timestamp_utc"] = datetime.now(timezone.utc).isoformat()

# Score for sorting
df["trigger_score"] = (
    df["confirmation_success_rate"].fillna(0) * 0.40
    + (df["avg_route_similarity_score"].fillna(0) * 0.20)
    + (df["exact_route_match_rate"].fillna(0) * 0.10)
    + (df["avg_confirmed_net_lamports"].fillna(0) / 100_000.0) * 0.20
    + (df["confidence_score_v2"].fillna(0) / 100.0) * 0.10
)

# Keep only trigger-worthy rows
triggers = df[df["trigger_status"] == "TRIGGER"].copy()

# Sort strongest first
triggers = triggers.sort_values(
    by=["trigger_score", "avg_confirmed_net_lamports", "confirmation_success_rate"],
    ascending=[False, False, False]
).head(MAX_TRIGGERS_PER_RUN)

# =========================
# OUTPUT
# =========================
output_cols = [
    "trigger_timestamp_utc",
    "watched_route_pair",
    "confirmation_tier",
    "confirmation_probe_count",
    "confirmation_success_rate",
    "strong_signal_rate",
    "very_strong_signal_rate",
    "avg_confirmed_net_lamports",
    "max_confirmed_net_lamports",
    "avg_route_similarity_score",
    "exact_route_match_rate",
    "best_size_sol",
    "confidence_score_v2",
    "watchlist_tier",
    "candidate_status",
    "trigger_status",
    "trigger_reason",
    "trigger_score",
]

output_cols = [c for c in output_cols if c in triggers.columns]
out_df = triggers[output_cols].copy()

out_df.to_parquet(OUTPUT_PARQUET, index=False)
out_df.to_csv(OUTPUT_CSV, index=False)

print("\n=== TRIGGER CANDIDATES BUILT ===")
print(f"Saved: {OUTPUT_PARQUET}")
print(f"Saved: {OUTPUT_CSV}")
print(f"Trigger rows: {len(out_df)}")
