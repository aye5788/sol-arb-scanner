import os
import time
import requests
import pandas as pd
from datetime import datetime, timezone

# =========================
# CONFIG
# =========================
WATCHLIST_PATH = "data/route_watchlist.parquet"
OUTPUT_PARQUET = "data/confirmation_results.parquet"
OUTPUT_CSV = "data/confirmation_results.csv"

JUPITER_QUOTE_URL = "https://lite-api.jup.ag/swap/v1/quote"

# Token mints
WSOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"

LAMPORTS_PER_SOL = 1_000_000_000
DEFAULT_TEST_SIZE_SOL = 0.5
MAX_ROUTES_TO_PROBE = 3
SLEEP_BETWEEN_ROUTES_SEC = 2

# Signal thresholds
STRONG_SIGNAL_LAMPORTS = 20_000
VERY_STRONG_SIGNAL_LAMPORTS = 75_000

# =========================
# HELPERS
# =========================
def safe_read_parquet(path):
    if os.path.exists(path):
        return pd.read_parquet(path)
    return None

def extract_route_label(quote_json):
    route_plan = quote_json.get("routePlan", [])
    labels = []

    for hop in route_plan:
        swap_info = hop.get("swapInfo", {})
        label = swap_info.get("label")
        if label:
            labels.append(label)

    if not labels:
        return "UNKNOWN"

    return " -> ".join(labels)

def get_quote(input_mint, output_mint, amount):
    params = {
        "inputMint": input_mint,
        "outputMint": output_mint,
        "amount": str(amount),
        "slippageBps": 50,
    }

    resp = requests.get(JUPITER_QUOTE_URL, params=params, timeout=20)
    resp.raise_for_status()
    return resp.json()

def classify_profit_bucket(net_estimated_lamports):
    if net_estimated_lamports >= VERY_STRONG_SIGNAL_LAMPORTS:
        return "VERY_STRONG"
    elif net_estimated_lamports >= STRONG_SIGNAL_LAMPORTS:
        return "STRONG"
    elif net_estimated_lamports > 0:
        return "WEAK_POSITIVE"
    else:
        return "NEGATIVE"

def route_label_match_score(watched_route, current_route):
    if not watched_route or not current_route:
        return 0.0

    watched_parts = set([x.strip() for x in str(watched_route).split("->")])
    current_parts = set([x.strip() for x in str(current_route).split("->")])

    if not watched_parts or not current_parts:
        return 0.0

    overlap = watched_parts.intersection(current_parts)
    union = watched_parts.union(current_parts)

    return round(len(overlap) / len(union), 3)

def probe_roundtrip(size_sol):
    input_amount = int(size_sol * LAMPORTS_PER_SOL)

    # Forward
    q1 = get_quote(WSOL_MINT, USDC_MINT, input_amount)
    usdc_out = int(q1["outAmount"])
    forward_route = extract_route_label(q1)

    # Reverse
    q2 = get_quote(USDC_MINT, WSOL_MINT, usdc_out)
    sol_back = int(q2["outAmount"])
    reverse_route = extract_route_label(q2)

    gross_profit = sol_back - input_amount
    flat_cost_lamports = 500
    net_estimated = gross_profit - flat_cost_lamports

    current_route_pair = f"{forward_route} -> {reverse_route}"

    return {
        "size_sol": size_sol,
        "initial_amount_lamports": input_amount,
        "sol_back_lamports": sol_back,
        "gross_profit_lamports": gross_profit,
        "net_estimated_lamports": net_estimated,
        "survived_positive": gross_profit > 0,
        "net_estimated_positive": net_estimated > 0,
        "forward_route_label": forward_route,
        "reverse_route_label": reverse_route,
        "current_route_pair": current_route_pair,
    }

# =========================
# LOAD WATCHLIST
# =========================
watchlist = safe_read_parquet(WATCHLIST_PATH)

if watchlist is None or watchlist.empty:
    raise FileNotFoundError("No watchlist available. Run build_decision_features.py first.")

tier_order = {"A": 0, "B": 1, "C": 2}
watchlist["tier_sort"] = watchlist["watchlist_tier"].map(tier_order).fillna(9)

watchlist = watchlist.sort_values(
    by=["tier_sort", "confidence_score_v2"],
    ascending=[True, False],
).drop(columns=["tier_sort"]).reset_index(drop=True)

watchlist = watchlist.head(MAX_ROUTES_TO_PROBE).copy()

results = []

print("\n=== STARTING TARGETED ROUTE PROBE ===\n")

# =========================
# PROBE LOOP
# =========================
for idx, row in watchlist.iterrows():
    watched_route = row.get("route_pair", "UNKNOWN")
    watched_tier = row.get("watchlist_tier", "N/A")
    watched_status = row.get("candidate_status", "N/A")
    watched_confidence = row.get("confidence_score_v2", None)

    size_sol = row.get("best_size_sol", DEFAULT_TEST_SIZE_SOL)
    if pd.isna(size_sol) or size_sol <= 0:
        size_sol = DEFAULT_TEST_SIZE_SOL

    print(f"[{idx+1}/{len(watchlist)}] Probing watched route:")
    print(f"  Watched Route: {watched_route}")
    print(f"  Tier: {watched_tier} | Status: {watched_status}")
    print(f"  Confidence: {watched_confidence:.2f}" if pd.notna(watched_confidence) else "  Confidence: N/A")
    print(f"  Size: {size_sol:.2f} SOL")

    try:
        probe = probe_roundtrip(size_sol)

        similarity_score = route_label_match_score(watched_route, probe["current_route_pair"])
        exact_match = str(watched_route).strip() == str(probe["current_route_pair"]).strip()

        strong_signal = probe["net_estimated_lamports"] >= STRONG_SIGNAL_LAMPORTS
        very_strong_signal = probe["net_estimated_lamports"] >= VERY_STRONG_SIGNAL_LAMPORTS
        profit_bucket = classify_profit_bucket(probe["net_estimated_lamports"])

        # ✅ UPDATED LOGIC (ONLY CHANGE)
        confirmation_success = (
            strong_signal and (exact_match or similarity_score >= 0.50)
        )

        result = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "watched_route_pair": watched_route,
            "watched_tier": watched_tier,
            "watched_status": watched_status,
            "watched_confidence_score_v2": watched_confidence,
            "route_label_exact_match": exact_match,
            "route_label_similarity_score": similarity_score,
            "confirmation_success": confirmation_success,
            "strong_signal": strong_signal,
            "very_strong_signal": very_strong_signal,
            "profit_bucket": profit_bucket,
            **probe,
        }

        results.append(result)

        print(f"  Current Route: {probe['current_route_pair']}")
        print(f"  Gross Profit: {probe['gross_profit_lamports']:,}")
        print(f"  Net Est: {probe['net_estimated_lamports']:,}")
        print(f"  Confirmation Success: {confirmation_success}")
        print(f"  Strong Signal: {strong_signal}")
        print(f"  Very Strong Signal: {very_strong_signal}")
        print(f"  Profit Bucket: {profit_bucket}")
        print(f"  Route Similarity Score: {similarity_score}\n")

    except Exception as e:
        print(f"  ERROR probing route: {e}\n")

    time.sleep(SLEEP_BETWEEN_ROUTES_SEC)

# =========================
# SAVE RESULTS
# =========================
if not results:
    print("No confirmation results were collected.")
    raise SystemExit

new_df = pd.DataFrame(results)

if os.path.exists(OUTPUT_PARQUET):
    old_df = pd.read_parquet(OUTPUT_PARQUET)
    out_df = pd.concat([old_df, new_df], ignore_index=True)
else:
    out_df = new_df.copy()

out_df.to_parquet(OUTPUT_PARQUET, index=False)
out_df.to_csv(OUTPUT_CSV, index=False)

print("\n=== DONE ===")
print(f"Saved: {OUTPUT_PARQUET}")
