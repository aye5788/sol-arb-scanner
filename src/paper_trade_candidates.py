import os
import time
import uuid
import requests
import pandas as pd
from datetime import datetime, timezone

# =========================
# CONFIG
# =========================
TRIGGER_PATH = "data/trigger_candidates.parquet"
OUTPUT_PARQUET = "data/paper_trades.parquet"
OUTPUT_CSV = "data/paper_trades.csv"

JUPITER_QUOTE_URL = "https://lite-api.jup.ag/swap/v1/quote"

WSOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"

LAMPORTS_PER_SOL = 1_000_000_000
DEFAULT_TEST_SIZE_SOL = 0.5
FLAT_COST_LAMPORTS = 500
PAPER_TRADE_DELAY_SEC = 5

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

    q1 = get_quote(WSOL_MINT, USDC_MINT, input_amount)
    usdc_out = int(q1["outAmount"])
    forward_route = extract_route_label(q1)

    q2 = get_quote(USDC_MINT, WSOL_MINT, usdc_out)
    sol_back = int(q2["outAmount"])
    reverse_route = extract_route_label(q2)

    gross_profit = sol_back - input_amount
    net_estimated = gross_profit - FLAT_COST_LAMPORTS

    current_route_pair = f"{forward_route} -> {reverse_route}"

    return {
        "size_sol": size_sol,
        "initial_amount_lamports": input_amount,
        "sol_back_lamports": sol_back,
        "gross_profit_lamports": gross_profit,
        "net_estimated_lamports": net_estimated,
        "forward_route_label": forward_route,
        "reverse_route_label": reverse_route,
        "current_route_pair": current_route_pair,
    }

def classify_paper_trade_result(entry_net, exit_net, similarity_score):
    decay = exit_net - entry_net

    if exit_net > 0 and similarity_score >= 0.50:
        if decay >= 0:
            return "WIN"
        return "WEAK_WIN"

    if exit_net > 0 and similarity_score < 0.50:
        return "FALSE_TRIGGER"

    return "FAIL"

# =========================
# LOAD TRIGGERS
# =========================
triggers = safe_read_parquet(TRIGGER_PATH)

if triggers is None or triggers.empty:
    raise FileNotFoundError("No trigger candidates available. Run build_trigger_candidates.py first.")

results = []

print("\n=== STARTING PAPER TRADE SIMULATION ===\n")

for idx, row in triggers.iterrows():
    route_pair = row.get("watched_route_pair", "UNKNOWN")
    size_sol = row.get("best_size_sol", DEFAULT_TEST_SIZE_SOL)
    entry_net = row.get("avg_confirmed_net_lamports", 0)
    confidence_score = row.get("confidence_score_v2", 0)
    confirmation_tier = row.get("confirmation_tier", "N/A")
    trigger_reason = row.get("trigger_reason", "N/A")

    if pd.isna(size_sol) or size_sol <= 0:
        size_sol = DEFAULT_TEST_SIZE_SOL

    print(f"[{idx+1}/{len(triggers)}] Paper trading route: {route_pair}")
    print(f"  Size: {size_sol:.2f} SOL")
    print(f"  Entry Net (from trigger): {entry_net:,}")
    print(f"  Waiting {PAPER_TRADE_DELAY_SEC}s for simulated outcome...")

    try:
        time.sleep(PAPER_TRADE_DELAY_SEC)

        exit_probe = probe_roundtrip(size_sol)
        similarity_score = route_label_match_score(route_pair, exit_probe["current_route_pair"])

        exit_net = exit_probe["net_estimated_lamports"]
        decay_lamports = exit_net - entry_net
        result_label = classify_paper_trade_result(entry_net, exit_net, similarity_score)

        result = {
            "paper_trade_id": str(uuid.uuid4()),
            "entry_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "route_pair": route_pair,
            "entry_size_sol": size_sol,
            "entry_net_estimated_lamports": entry_net,
            "entry_confidence_score": confidence_score,
            "entry_confirmation_tier": confirmation_tier,
            "entry_trigger_reason": trigger_reason,
            "exit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "exit_net_estimated_lamports": exit_net,
            "exit_forward_route_label": exit_probe["forward_route_label"],
            "exit_reverse_route_label": exit_probe["reverse_route_label"],
            "exit_current_route_pair": exit_probe["current_route_pair"],
            "route_similarity_score": similarity_score,
            "decay_lamports": decay_lamports,
            "paper_trade_result": result_label,
        }

        results.append(result)

        print(f"  Exit Net: {exit_net:,}")
        print(f"  Similarity: {similarity_score}")
        print(f"  Decay: {decay_lamports:,}")
        print(f"  Result: {result_label}\n")

    except Exception as e:
        print(f"  ERROR simulating paper trade: {e}\n")

# =========================
# SAVE RESULTS
# =========================
if not results:
    print("No paper trade results were collected.")
    raise SystemExit

new_df = pd.DataFrame(results)

if os.path.exists(OUTPUT_PARQUET):
    old_df = pd.read_parquet(OUTPUT_PARQUET)
    out_df = pd.concat([old_df, new_df], ignore_index=True)
else:
    out_df = new_df.copy()

out_df.to_parquet(OUTPUT_PARQUET, index=False)
out_df.to_csv(OUTPUT_CSV, index=False)

print("\n=== PAPER TRADE SIMULATION COMPLETE ===")
print(f"Saved: {OUTPUT_PARQUET}")
print(f"Saved: {OUTPUT_CSV}")
print(f"Paper trades added: {len(new_df)}")
