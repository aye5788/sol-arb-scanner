import os
import pandas as pd


INPUT_CSV = "data/jupiter_quotes.csv"
OUTPUT_CSV = "data/route_summary.csv"
OUTPUT_PARQUET = "data/route_summary.parquet"


def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"Could not find input file: {INPUT_CSV}")

    print(f"Loading: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)

    print(f"Rows loaded: {len(df)}")
    print("Columns:")
    print(list(df.columns))
    print()

    # Build a clean route pair label
    df["recheck_route_pair"] = (
        df["recheck_forward_route_label"].astype(str)
        + " -> "
        + df["recheck_reverse_route_label"].astype(str)
    )

    # Make sure booleans are really booleans
    if df["survived_positive"].dtype != bool:
        df["survived_positive"] = (
            df["survived_positive"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"true": True, "false": False})
        )

    if df["net_estimated_positive"].dtype != bool:
        df["net_estimated_positive"] = (
            df["net_estimated_positive"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"true": True, "false": False})
        )

    # Fill any NaNs just in case
    numeric_cols = [
        "test_size_sol",
        "initial_profit_lamports",
        "initial_profit_pct",
        "recheck_profit_lamports",
        "recheck_profit_pct",
        "decay_lamports",
        "decay_pct_points",
        "net_estimated_lamports",
        "initial_forward_price_impact_pct",
        "initial_reverse_price_impact_pct",
        "recheck_forward_price_impact_pct",
        "recheck_reverse_price_impact_pct",
        "initial_forward_time_taken",
        "initial_reverse_time_taken",
        "recheck_forward_time_taken",
        "recheck_reverse_time_taken",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Group by route pair
    summary = (
        df.groupby("recheck_route_pair")
        .agg(
            count=("recheck_route_pair", "size"),
            survived_positive_count=("survived_positive", "sum"),
            net_positive_count=("net_estimated_positive", "sum"),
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

    # Add rates
    summary["survived_positive_rate"] = summary["survived_positive_count"] / summary["count"]
    summary["net_positive_rate"] = summary["net_positive_count"] / summary["count"]

    # Reorder columns for readability
    ordered_cols = [
        "recheck_route_pair",
        "count",
        "survived_positive_count",
        "survived_positive_rate",
        "net_positive_count",
        "net_positive_rate",
        "avg_test_size_sol",
        "avg_initial_profit_lamports",
        "avg_initial_profit_pct",
        "avg_recheck_profit_lamports",
        "avg_recheck_profit_pct",
        "avg_decay_lamports",
        "avg_decay_pct_points",
        "avg_net_estimated_lamports",
        "max_net_estimated_lamports",
        "avg_initial_forward_price_impact_pct",
        "avg_initial_reverse_price_impact_pct",
        "avg_recheck_forward_price_impact_pct",
        "avg_recheck_reverse_price_impact_pct",
        "avg_initial_forward_time_taken",
        "avg_initial_reverse_time_taken",
        "avg_recheck_forward_time_taken",
        "avg_recheck_reverse_time_taken",
    ]

    summary = summary[ordered_cols]

    # Sort by best route families
    summary = summary.sort_values(
        by=["net_positive_count", "avg_net_estimated_lamports", "count"],
        ascending=[False, False, False]
    )

    # Save
    os.makedirs("data", exist_ok=True)
    summary.to_csv(OUTPUT_CSV, index=False)
    summary.to_parquet(OUTPUT_PARQUET, index=False)

    print("\nSaved outputs:")
    print(f"- {OUTPUT_CSV}")
    print(f"- {OUTPUT_PARQUET}")

    print("\nTop route families:")
    print(summary.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
