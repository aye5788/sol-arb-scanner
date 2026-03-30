import os
import numpy as np
import pandas as pd


# =========================
# CONFIG
# =========================
DATA_DIR = "data"

ROUTE_SUMMARY_PATH = os.path.join(DATA_DIR, "route_summary.parquet")
TOP_CANDIDATES_PATH = os.path.join(DATA_DIR, "top_candidates.parquet")
PRIORITY_HITS_PATH = os.path.join(DATA_DIR, "priority_hits.parquet")
RAW_QUOTES_PATH = os.path.join(DATA_DIR, "jupiter_quotes.parquet")

DECISION_FEATURES_PARQUET = os.path.join(DATA_DIR, "decision_features.parquet")
DECISION_FEATURES_CSV = os.path.join(DATA_DIR, "decision_features.csv")

ROUTE_WATCHLIST_PARQUET = os.path.join(DATA_DIR, "route_watchlist.parquet")
ROUTE_WATCHLIST_CSV = os.path.join(DATA_DIR, "route_watchlist.csv")


# =========================
# HELPERS
# =========================
def safe_read_parquet(path: str):
    if os.path.exists(path):
        return pd.read_parquet(path)
    return None


def build_route_pair_from_raw(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a unified route_pair for raw quote rows from recheck route labels.
    """
    df = df.copy()

    if "route_pair" in df.columns:
        return df

    if "recheck_forward_route_label" in df.columns and "recheck_reverse_route_label" in df.columns:
        df["route_pair"] = (
            df["recheck_forward_route_label"].astype(str)
            + " -> "
            + df["recheck_reverse_route_label"].astype(str)
        )
        return df

    raise ValueError(f"Could not build route_pair from raw quotes. Columns: {list(df.columns)}")


def ensure_route_pair(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """
    Standardize route_pair across files.
    """
    df = df.copy()

    if "route_pair" in df.columns:
        return df

    if "recheck_route_pair" in df.columns:
        df["route_pair"] = df["recheck_route_pair"].astype(str)
        return df

    if "recheck_forward_route_label" in df.columns and "recheck_reverse_route_label" in df.columns:
        df["route_pair"] = (
            df["recheck_forward_route_label"].astype(str)
            + " -> "
            + df["recheck_reverse_route_label"].astype(str)
        )
        return df

    raise ValueError(
        f"[{source_name}] Could not construct route_pair. Available columns: {list(df.columns)}"
    )


def coalesce(df: pd.DataFrame, candidates, default=np.nan):
    """
    Return first existing column from candidates.
    """
    for c in candidates:
        if c in df.columns:
            return df[c]
    return pd.Series([default] * len(df), index=df.index)


# =========================
# LOAD DATA
# =========================
route_summary = safe_read_parquet(ROUTE_SUMMARY_PATH)
top_candidates = safe_read_parquet(TOP_CANDIDATES_PATH)
priority_hits = safe_read_parquet(PRIORITY_HITS_PATH)
raw_quotes = safe_read_parquet(RAW_QUOTES_PATH)

if route_summary is None:
    raise FileNotFoundError(f"Missing required file: {ROUTE_SUMMARY_PATH}")

route_summary = ensure_route_pair(route_summary, "route_summary")

if top_candidates is not None:
    top_candidates = ensure_route_pair(top_candidates, "top_candidates")

if priority_hits is not None:
    priority_hits = ensure_route_pair(priority_hits, "priority_hits")

if raw_quotes is not None:
    raw_quotes = build_route_pair_from_raw(raw_quotes)
    if "timestamp_utc" in raw_quotes.columns:
        raw_quotes["timestamp_utc"] = pd.to_datetime(raw_quotes["timestamp_utc"], errors="coerce", utc=True)


# =========================
# BASE FRAME FROM ROUTE SUMMARY
# =========================
df = route_summary.copy()

# Standardize labels
if "forward_route_label" not in df.columns:
    df["forward_route_label"] = np.nan

if "reverse_route_label" not in df.columns:
    df["reverse_route_label"] = np.nan

# =========================
# CORE FEATURES FROM ROUTE SUMMARY
# =========================
df["obs_count"] = coalesce(df, ["count", "obs_count"]).fillna(0)
df["unique_scan_count"] = df["obs_count"]  # current best proxy

df["survived_positive_rate"] = coalesce(df, ["survived_positive_rate"]).fillna(0)
df["net_positive_rate"] = coalesce(df, ["net_positive_rate"]).fillna(0)

df["avg_net_estimated_lamports"] = coalesce(df, ["avg_net_estimated_lamports"]).fillna(0)
df["median_net_estimated_lamports"] = df["avg_net_estimated_lamports"]  # until richer agg exists
df["max_net_estimated_lamports"] = df["avg_net_estimated_lamports"]     # placeholder until enriched below

df["std_net_estimated_lamports"] = 0.0
df["avg_decay_lamports"] = 0.0
df["cv_net_estimated"] = 999.0

df["sizes_tested_count"] = 1
df["best_size_sol"] = coalesce(df, ["avg_test_size_sol"]).fillna(np.nan)
df["size_robustness_score"] = 0.25  # base fallback, improved below if raw exists

df["hours_since_last_seen"] = 999.0
df["recent_24h_obs_count"] = 0
df["recent_avg_net_estimated_lamports"] = df["avg_net_estimated_lamports"]
df["net_trend_delta"] = 0.0


# =========================
# ENRICH FROM RAW QUOTES IF AVAILABLE
# =========================
if raw_quotes is not None and len(raw_quotes) > 0:
    # Aggregate raw route-level stats
    raw_group = raw_quotes.groupby("route_pair").agg(
        raw_obs_count=("route_pair", "size"),
        std_net_estimated_lamports=("net_estimated_lamports", "std"),
        max_net_estimated_lamports=("net_estimated_lamports", "max"),
        avg_decay_lamports=("decay_lamports", "mean"),
        sizes_tested_count=("test_size_sol", "nunique"),
        best_size_sol=("test_size_sol", lambda s: s.mode().iloc[0] if len(s.mode()) > 0 else np.nan),
        last_seen_ts=("timestamp_utc", "max"),
    ).reset_index()

    raw_group["std_net_estimated_lamports"] = raw_group["std_net_estimated_lamports"].fillna(0)
    raw_group["avg_decay_lamports"] = raw_group["avg_decay_lamports"].fillna(0)

    df = df.merge(raw_group, on="route_pair", how="left", suffixes=("", "_raw"))

    # Prefer raw-enriched values if present
    df["max_net_estimated_lamports"] = df["max_net_estimated_lamports_raw"].fillna(df["max_net_estimated_lamports"])
    df["std_net_estimated_lamports"] = df["std_net_estimated_lamports_raw"].fillna(df["std_net_estimated_lamports"])
    df["avg_decay_lamports"] = df["avg_decay_lamports_raw"].fillna(df["avg_decay_lamports"])
    df["sizes_tested_count"] = df["sizes_tested_count_raw"].fillna(df["sizes_tested_count"])
    df["best_size_sol"] = df["best_size_sol_raw"].fillna(df["best_size_sol"])

    # Size robustness
    df["size_robustness_score"] = np.minimum(df["sizes_tested_count"] / 4.0, 1.0)

    # Coefficient of variation
    df["cv_net_estimated"] = np.where(
        df["avg_net_estimated_lamports"].abs() > 0,
        df["std_net_estimated_lamports"] / df["avg_net_estimated_lamports"].abs(),
        999.0
    )

    # Freshness
    now_utc = pd.Timestamp.now(tz="UTC")
    df["hours_since_last_seen"] = (
        (now_utc - df["last_seen_ts"]).dt.total_seconds() / 3600.0
    )
    df["hours_since_last_seen"] = df["hours_since_last_seen"].fillna(999.0)

    # Recent 24h counts + recent avg net
    if "timestamp_utc" in raw_quotes.columns:
        recent_cut = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=24)
        recent_quotes = raw_quotes[raw_quotes["timestamp_utc"] >= recent_cut].copy()

        recent_counts = recent_quotes.groupby("route_pair").size().reset_index(name="recent_24h_obs_count")
        recent_avg = (
            recent_quotes.groupby("route_pair")["net_estimated_lamports"]
            .mean()
            .reset_index(name="recent_avg_net_estimated_lamports")
        )

        df = df.merge(recent_counts, on="route_pair", how="left", suffixes=("", "_recentcount"))
        df = df.merge(recent_avg, on="route_pair", how="left", suffixes=("", "_recentavg"))

        df["recent_24h_obs_count"] = df["recent_24h_obs_count"].fillna(0)
        df["recent_avg_net_estimated_lamports"] = df["recent_avg_net_estimated_lamports"].fillna(
            df["avg_net_estimated_lamports"]
        )
        df["net_trend_delta"] = (
            df["recent_avg_net_estimated_lamports"] - df["avg_net_estimated_lamports"]
        )

    # Cleanup temporary columns if they exist
    for c in [
        "max_net_estimated_lamports_raw",
        "std_net_estimated_lamports_raw",
        "avg_decay_lamports_raw",
        "sizes_tested_count_raw",
        "best_size_sol_raw",
        "last_seen_ts",
        "raw_obs_count",
    ]:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)


# =========================
# SCORE COMPONENTS
# =========================

# 1) Recurrence Score
recurrence_score = np.minimum(df["obs_count"] / 10.0, 1.0) + np.minimum(df["unique_scan_count"] / 5.0, 0.5)

# 2) Survival Score
survival_score = (df["survived_positive_rate"] * 1.2) + (df["net_positive_rate"] * 0.8)

# 3) Profitability Score
profit_score = (
    np.minimum(df["avg_net_estimated_lamports"] / 50000.0, 1.0) * 1.5
    + np.minimum(df["max_net_estimated_lamports"] / 100000.0, 1.0) * 0.5
)

# 4) Stability Penalty
stability_penalty = np.minimum(df["cv_net_estimated"], 2.0) * 0.75

# 5) Decay Penalty
decay_penalty = np.minimum(df["avg_decay_lamports"].abs() / 50000.0, 1.0)

# 6) Size Score
size_score = df["size_robustness_score"]

# 7) Freshness Score
freshness_score = np.maximum(0, 1 - (df["hours_since_last_seen"] / 24.0))

df["confidence_score_v2"] = (
    recurrence_score
    + survival_score
    + profit_score
    + size_score
    + freshness_score
    - stability_penalty
    - decay_penalty
)

# =========================
# WATCHLIST TIER / STATUS
# =========================
def assign_tier(row):
    if (
        row["confidence_score_v2"] >= 3.5
        and row["obs_count"] >= 3
        and row["survived_positive_rate"] >= 0.6
    ):
        return "A"
    elif row["confidence_score_v2"] >= 2.0:
        return "B"
    else:
        return "C"


def assign_status(row):
    if row["watchlist_tier"] == "A" and row["recent_24h_obs_count"] >= 2:
        return "PROMOTE"
    elif row["watchlist_tier"] == "A":
        return "RETEST"
    elif row["watchlist_tier"] == "B":
        return "MONITOR"
    else:
        return "DEMOTE"


df["watchlist_tier"] = df.apply(assign_tier, axis=1)
df["candidate_status"] = df.apply(assign_status, axis=1)

# =========================
# FINAL OUTPUT ORDER
# =========================
final_cols = [
    "route_pair",
    "forward_route_label",
    "reverse_route_label",
    "obs_count",
    "unique_scan_count",
    "hours_since_last_seen",
    "survived_positive_rate",
    "net_positive_rate",
    "avg_net_estimated_lamports",
    "median_net_estimated_lamports",
    "max_net_estimated_lamports",
    "std_net_estimated_lamports",
    "cv_net_estimated",
    "avg_decay_lamports",
    "sizes_tested_count",
    "best_size_sol",
    "size_robustness_score",
    "recent_24h_obs_count",
    "recent_avg_net_estimated_lamports",
    "net_trend_delta",
    "confidence_score_v2",
    "watchlist_tier",
    "candidate_status",
]

final_cols = [c for c in final_cols if c in df.columns]
df = df[final_cols].copy()

# Sort strongest first
tier_order = {"A": 0, "B": 1, "C": 2}
df["tier_sort"] = df["watchlist_tier"].map(tier_order)
df = df.sort_values(
    by=["tier_sort", "confidence_score_v2", "avg_net_estimated_lamports"],
    ascending=[True, False, False]
).drop(columns=["tier_sort"]).reset_index(drop=True)

# =========================
# SAVE OUTPUTS
# =========================
df.to_parquet(DECISION_FEATURES_PARQUET, index=False)
df.to_csv(DECISION_FEATURES_CSV, index=False)

watchlist = df[df["watchlist_tier"].isin(["A", "B"])].copy()
watchlist.to_parquet(ROUTE_WATCHLIST_PARQUET, index=False)
watchlist.to_csv(ROUTE_WATCHLIST_CSV, index=False)

print("\nDone.")
print(f"Saved: {DECISION_FEATURES_PARQUET}")
print(f"Saved: {DECISION_FEATURES_CSV}")
print(f"Saved: {ROUTE_WATCHLIST_PARQUET}")
print(f"Saved: {ROUTE_WATCHLIST_CSV}")

print("\nTop 20 decision features:")
print(df.head(20).to_string(index=False))
