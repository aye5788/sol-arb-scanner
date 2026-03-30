import pandas as pd
from pathlib import Path

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 60)

DATA_DIR = Path("data")

quotes_path = DATA_DIR / "jupiter_quotes.csv"
summary_path = DATA_DIR / "route_summary.csv"
top_path = DATA_DIR / "top_candidates.csv"
hits_path = DATA_DIR / "priority_hits.csv"

print("\n=== SOL ARB MONITOR ===\n")

# -----------------------------
# File check
# -----------------------------
for p in [quotes_path, summary_path, top_path, hits_path]:
    print(f"{p.name}: {'FOUND' if p.exists() else 'MISSING'}")

print()

def safe_read(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as e:
            print(f"Error reading {path.name}: {e}")
            return pd.DataFrame()
    return pd.DataFrame()

quotes = safe_read(quotes_path)
summary = safe_read(summary_path)
top = safe_read(top_path)
hits = safe_read(hits_path)

# -----------------------------
# RAW QUOTES
# -----------------------------
print("=== RAW QUOTES ===")
if not quotes.empty:
    print(f"Rows: {len(quotes)}")
    print(f"Latest timestamp: {quotes['timestamp_utc'].max() if 'timestamp_utc' in quotes.columns else 'N/A'}")
    print(f"Unique test sizes: {sorted(quotes['test_size_sol'].dropna().unique().tolist()) if 'test_size_sol' in quotes.columns else 'N/A'}")
    if 'survived_positive' in quotes.columns:
        print(f"Survived positive count: {int(quotes['survived_positive'].sum())}")
    if 'net_estimated_positive' in quotes.columns:
        print(f"Net estimated positive count: {int(quotes['net_estimated_positive'].sum())}")
else:
    print("No raw quote data found.")

print()

# -----------------------------
# ROUTE SUMMARY
# -----------------------------
print("=== ROUTE SUMMARY (Top 10 by route_score) ===")
if not summary.empty:
    cols = [
        "recheck_route_pair",
        "count",
        "survived_positive_rate",
        "net_positive_rate",
        "avg_test_size_sol",
        "avg_net_estimated_lamports",
        "route_score"
    ]
    cols = [c for c in cols if c in summary.columns]

    if "route_score" in summary.columns:
        view = summary.sort_values("route_score", ascending=False)[cols].head(10)
    else:
        view = summary[cols].head(10)

    print(view.to_string(index=False))
else:
    print("No route summary found.")

print()

# -----------------------------
# TOP CANDIDATES
# -----------------------------
print("=== TOP CANDIDATES ===")
if not top.empty:
    cols = [
        "recheck_route_pair",
        "route_score",
        "count",
        "survived_positive_rate",
        "net_positive_rate",
        "avg_test_size_sol",
        "avg_net_estimated_lamports"
    ]
    cols = [c for c in cols if c in top.columns]
    print(top[cols].to_string(index=False))
else:
    print("No top candidates found.")

print()

# -----------------------------
# PRIORITY HITS
# -----------------------------
print("=== PRIORITY HITS ===")
if not hits.empty:
    cols = [
        "timestamp_utc",
        "route_pair",
        "size_sol",
        "initial_profit_lamports",
        "recheck_profit_lamports",
        "net_estimated_lamports",
        "survived_positive",
        "net_estimated_positive"
    ]
    cols = [c for c in cols if c in hits.columns]
    print(hits[cols].tail(10).to_string(index=False))
else:
    print("No priority hits found.")

print("\n=== END MONITOR ===\n")
