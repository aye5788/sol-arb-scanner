import os
import pandas as pd

INPUT_CSV = "data/route_summary.csv"
OUTPUT_CSV = "data/top_candidates.csv"
OUTPUT_PARQUET = "data/top_candidates.parquet"

if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(f"{INPUT_CSV} not found")

df = pd.read_csv(INPUT_CSV)

# Conservative filter
top = df[
    (df["count"] >= 2) &
    (df["survived_positive_rate"] >= 0.50)
].copy()

top = top.sort_values("route_score", ascending=False)

top.to_csv(OUTPUT_CSV, index=False)
top.to_parquet(OUTPUT_PARQUET, index=False)

print("Top candidates:")
print(top.head(15).to_string(index=False))

print("\nSaved to:")
print(f"- {OUTPUT_CSV}")
print(f"- {OUTPUT_PARQUET}")
