import os
import pandas as pd
import numpy as np

# =========================
# CONFIG
# =========================
INPUT_PATH = "data/confirmation_results.parquet"
OUTPUT_PARQUET = "data/confirmation_summary.parquet"
OUTPUT_CSV = "data/confirmation_summary.csv"


# =========================
# HELPERS
# =========================
def safe_bool_mean(series):
    if series is None or len(series) == 0:
        return 0.0
    return float(pd.Series(series).fillna(False).astype(bool).mean())


def safe_numeric_mean(series):
    if series is None or len(series) == 0:
        return 0.0
    return float(pd.to_numeric(series, errors="coerce").dropna().mean()) if pd.to_numeric(series, errors="coerce").dropna().shape[0] > 0 else 0.0


def safe_numeric_max(series):
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.max()) if len(vals) > 0 else 0.0


def safe_numeric_min(series):
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.min()) if len(vals) > 0 else 0.0


def safe_numeric_std(series):
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.std()) if len(vals) > 1 else 0.0


def classify_confirmation_tier(row):
    """
    Final tiering for persistence / reliability.
    """
    probes = row["confirmation_probe_count"]
    success = row["confirmation_success_rate"]
    strong = row["strong_signal_rate"]
    avg_profit = row["avg_confirmed_net_lamports"]
    persistence = row["persistence_score"]

    if probes >= 3 and success >= 0.80 and strong >= 0.50 and avg_profit >= 20_000 and persistence >= 4.0:
        return "CONFIRMED_A"
    elif probes >= 2 and success >= 0.60 and avg_profit >= 10_000 and persistence >= 3.0:
        return "CONFIRMED_B"
    elif probes >= 1 and success > 0:
        return "CONFIRMED_C"
    else:
        return "UNCONFIRMED"


def compute_persistence_score(row):
    """
    Weighted persistence score:
    - success matters most
    - strong signals matter a lot
    - average profit matters
    - similarity is a bonus, not required
    """
    success_component = row["confirmation_success_rate"] * 3.0
    strong_component = row["strong_signal_rate"] * 2.0
    very_strong_component = row["very_strong_signal_rate"] * 1.0
    profit_component = min(row["avg_confirmed_net_lamports"] / 50_000, 2.0)
    similarity_component = row["avg_route_similarity_score"] * 1.0

    return round(
        success_component +
        strong_component +
        very_strong_component +
        profit_component +
        similarity_component,
        3
    )


# =========================
# LOAD DATA
# =========================
if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(f"Missing input file: {INPUT_PATH}")

df = pd.read_parquet(INPUT_PATH)

if df.empty:
    raise ValueError("confirmation_results.parquet exists but is empty.")

# Normalize expected fields if older rows are present
expected_bool_cols = [
    "confirmation_success",
    "strong_signal",
    "very_strong_signal",
    "route_label_exact_match",
    "survived_positive",
    "net_estimated_positive"
]

for col in expected_bool_cols:
    if col not in df.columns:
        df[col] = False

expected_numeric_cols = [
    "net_estimated_lamports",
    "gross_profit_lamports",
    "route_label_similarity_score",
    "watched_confidence_score_v2",
    "size_sol"
]

for col in expected_numeric_cols:
    if col not in df.columns:
        df[col] = np.nan

if "watched_route_pair" not in df.columns:
    raise ValueError("Expected column 'watched_route_pair' not found in confirmation_results.parquet")

# Sort chronologically
if "timestamp_utc" in df.columns:
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], errors="coerce", utc=True)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

# =========================
# BUILD SUMMARY
# =========================
summary_rows = []

for route, grp in df.groupby("watched_route_pair", dropna=False):
    grp = grp.sort_values("timestamp_utc") if "timestamp_utc" in grp.columns else grp.copy()

    latest = grp.iloc[-1]

    row = {
        "watched_route_pair": route,
        "confirmation_probe_count": len(grp),

        # Latest metadata
        "latest_watched_tier": latest.get("watched_tier", None),
        "latest_watched_status": latest.get("watched_status", None),
        "latest_watched_confidence_score_v2": latest.get("watched_confidence_score_v2", np.nan),
        "latest_timestamp_utc": latest.get("timestamp_utc", pd.NaT),

        # Success metrics
        "confirmation_success_rate": round(safe_bool_mean(grp["confirmation_success"]), 4),
        "strong_signal_rate": round(safe_bool_mean(grp["strong_signal"]), 4),
        "very_strong_signal_rate": round(safe_bool_mean(grp["very_strong_signal"]), 4),

        # Profit metrics
        "avg_confirmed_net_lamports": round(safe_numeric_mean(grp["net_estimated_lamports"]), 2),
        "max_confirmed_net_lamports": round(safe_numeric_max(grp["net_estimated_lamports"]), 2),
        "min_confirmed_net_lamports": round(safe_numeric_min(grp["net_estimated_lamports"]), 2),
        "std_confirmed_net_lamports": round(safe_numeric_std(grp["net_estimated_lamports"]), 2),

        "avg_gross_profit_lamports": round(safe_numeric_mean(grp["gross_profit_lamports"]), 2),
        "max_gross_profit_lamports": round(safe_numeric_max(grp["gross_profit_lamports"]), 2),

        # Route behavior
        "avg_route_similarity_score": round(safe_numeric_mean(grp["route_label_similarity_score"]), 4),
        "exact_route_match_rate": round(safe_bool_mean(grp["route_label_exact_match"]), 4),

        # Probe behavior
        "avg_probe_size_sol": round(safe_numeric_mean(grp["size_sol"]), 4),

        # Latest observed route expression
        "latest_current_route_pair": latest.get("current_route_pair", None),
        "latest_forward_route_label": latest.get("forward_route_label", None),
        "latest_reverse_route_label": latest.get("reverse_route_label", None),

        # Last observed result
        "latest_net_estimated_lamports": latest.get("net_estimated_lamports", np.nan),
        "latest_profit_bucket": latest.get("profit_bucket", None),
        "latest_confirmation_success": latest.get("confirmation_success", False),
        "latest_strong_signal": latest.get("strong_signal", False),
        "latest_very_strong_signal": latest.get("very_strong_signal", False),
    }

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)

# =========================
# SCORE + TIER
# =========================
summary_df["persistence_score"] = summary_df.apply(compute_persistence_score, axis=1)
summary_df["confirmation_tier"] = summary_df.apply(classify_confirmation_tier, axis=1)

# Nice sort
tier_order = {
    "CONFIRMED_A": 0,
    "CONFIRMED_B": 1,
    "CONFIRMED_C": 2,
    "UNCONFIRMED": 3
}
summary_df["tier_sort"] = summary_df["confirmation_tier"].map(tier_order).fillna(9)

summary_df = summary_df.sort_values(
    by=["tier_sort", "persistence_score", "avg_confirmed_net_lamports"],
    ascending=[True, False, False]
).drop(columns=["tier_sort"]).reset_index(drop=True)

# =========================
# SAVE
# =========================
summary_df.to_parquet(OUTPUT_PARQUET, index=False)
summary_df.to_csv(OUTPUT_CSV, index=False)

print("=== CONFIRMATION SUMMARY BUILT ===")
print(f"Saved: {OUTPUT_PARQUET}")
print(f"Saved: {OUTPUT_CSV}")

print("\nLatest confirmation summary:")
print(summary_df.to_string(index=False))
