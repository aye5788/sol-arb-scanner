import os
import time
import requests
import pandas as pd
from datetime import datetime, timezone

# =========================
# CONFIG
# =========================
JUPITER_QUOTE_URL = "https://lite-api.jup.ag/swap/v1/quote"

WSOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"

SLIPPAGE_BPS = 50  # 0.50%
TEST_SIZES_SOL = [0.5, 1.0, 2.0]   # realistic sizes only
SCAN_INTERVAL_SEC = 15             # pause between iterations
MAX_ITERATIONS = 3                 # per scheduled run
RECHECK_WAIT_SEC = 1.5             # pause between initial and recheck

OUTPUT_CSV = "data/jupiter_quotes.csv"
OUTPUT_PARQUET = "data/jupiter_quotes.parquet"

os.makedirs("data", exist_ok=True)


# =========================
# HELPERS
# =========================
def sol_to_lamports(sol_amount: float) -> int:
    return int(sol_amount * 1_000_000_000)


def safe_float(x, default=0.0):
    try:
        return float(x)
    except:
        return default


def get_quote(input_mint: str, output_mint: str, amount: int, max_retries: int = 3):
    params = {
        "inputMint": input_mint,
        "outputMint": output_mint,
        "amount": amount,
        "slippageBps": SLIPPAGE_BPS,
        "swapMode": "ExactIn",
    }

    for attempt in range(max_retries):
        try:
            response = requests.get(JUPITER_QUOTE_URL, params=params, timeout=15)

            if response.status_code == 429:
                wait_time = 5 * (attempt + 1)
                print(f"429 rate limit hit. Sleeping {wait_time}s before retry...")
                time.sleep(wait_time)
                continue

            response.raise_for_status()
            return response.json()

        except requests.RequestException as e:
            if attempt == max_retries - 1:
                raise e
            wait_time = 3 * (attempt + 1)
            print(f"Quote request failed: {e}. Retrying in {wait_time}s...")
            time.sleep(wait_time)

    raise RuntimeError("Failed to fetch quote after retries.")


def extract_route_label(quote_json):
    route_plan = quote_json.get("routePlan", [])
    if not route_plan:
        return "Unknown"

    labels = []
    for leg in route_plan:
        swap_info = leg.get("swapInfo", {})
        label = swap_info.get("label", "Unknown")
        labels.append(label)

    return " -> ".join(labels)


def extract_price_impact_pct(quote_json):
    return safe_float(quote_json.get("priceImpactPct", 0.0))


def extract_context_slot(quote_json):
    return quote_json.get("contextSlot", None)


def run_round_trip(sol_size: float):
    start_lamports = sol_to_lamports(sol_size)
    timestamp = datetime.now(timezone.utc).isoformat()

    try:
        # -------------------------
        # Initial Forward: WSOL -> USDC
        # -------------------------
        t0 = time.time()
        q1 = get_quote(WSOL_MINT, USDC_MINT, start_lamports)
        t1 = time.time()

        initial_usdc_received = int(q1["outAmount"])
        initial_forward_route = extract_route_label(q1)
        initial_forward_price_impact_pct = extract_price_impact_pct(q1)
        initial_forward_context_slot = extract_context_slot(q1)

        # -------------------------
        # Initial Reverse: USDC -> WSOL
        # -------------------------
        q2 = get_quote(USDC_MINT, WSOL_MINT, initial_usdc_received)
        t2 = time.time()

        initial_wsol_returned = int(q2["outAmount"])
        initial_reverse_route = extract_route_label(q2)
        initial_reverse_price_impact_pct = extract_price_impact_pct(q2)
        initial_reverse_context_slot = extract_context_slot(q2)

        initial_profit_lamports = initial_wsol_returned - start_lamports
        initial_profit_pct = initial_profit_lamports / start_lamports

        # -------------------------
        # Wait, then Recheck
        # -------------------------
        time.sleep(RECHECK_WAIT_SEC)

        # -------------------------
        # Recheck Forward: WSOL -> USDC
        # -------------------------
        t3 = time.time()
        q3 = get_quote(WSOL_MINT, USDC_MINT, start_lamports)
        t4 = time.time()

        recheck_usdc_received = int(q3["outAmount"])
        recheck_forward_route = extract_route_label(q3)
        recheck_forward_price_impact_pct = extract_price_impact_pct(q3)
        recheck_forward_context_slot = extract_context_slot(q3)

        # -------------------------
        # Recheck Reverse: USDC -> WSOL
        # -------------------------
        q4 = get_quote(USDC_MINT, WSOL_MINT, recheck_usdc_received)
        t5 = time.time()

        recheck_wsol_returned = int(q4["outAmount"])
        recheck_reverse_route = extract_route_label(q4)
        recheck_reverse_price_impact_pct = extract_price_impact_pct(q4)
        recheck_reverse_context_slot = extract_context_slot(q4)

        recheck_profit_lamports = recheck_wsol_returned - start_lamports
        recheck_profit_pct = recheck_profit_lamports / start_lamports

        decay_lamports = recheck_profit_lamports - initial_profit_lamports
        decay_pct_points = recheck_profit_pct - initial_profit_pct

        survived_positive = recheck_profit_lamports > 0

        # simple "net after rough friction" estimate
        # rough placeholder friction = 500 lamports
        net_estimated_lamports = recheck_profit_lamports - 500
        net_estimated_positive = net_estimated_lamports > 0

        row = {
            "timestamp_utc": timestamp,
            "test_size_sol": sol_size,
            "start_wsol_lamports": start_lamports,

            "initial_usdc_received": initial_usdc_received,
            "initial_wsol_returned": initial_wsol_returned,
            "initial_profit_lamports": initial_profit_lamports,
            "initial_profit_pct": initial_profit_pct,
            "initial_forward_route_label": initial_forward_route,
            "initial_reverse_route_label": initial_reverse_route,

            "recheck_usdc_received": recheck_usdc_received,
            "recheck_wsol_returned": recheck_wsol_returned,
            "recheck_profit_lamports": recheck_profit_lamports,
            "recheck_profit_pct": recheck_profit_pct,
            "recheck_forward_route_label": recheck_forward_route,
            "recheck_reverse_route_label": recheck_reverse_route,

            "decay_lamports": decay_lamports,
            "decay_pct_points": decay_pct_points,
            "survived_positive": survived_positive,

            "net_estimated_lamports": net_estimated_lamports,
            "net_estimated_positive": net_estimated_positive,

            "initial_forward_price_impact_pct": initial_forward_price_impact_pct,
            "initial_reverse_price_impact_pct": initial_reverse_price_impact_pct,
            "recheck_forward_price_impact_pct": recheck_forward_price_impact_pct,
            "recheck_reverse_price_impact_pct": recheck_reverse_price_impact_pct,

            "initial_forward_context_slot": initial_forward_context_slot,
            "initial_reverse_context_slot": initial_reverse_context_slot,
            "recheck_forward_context_slot": recheck_forward_context_slot,
            "recheck_reverse_context_slot": recheck_reverse_context_slot,

            "initial_forward_time_taken": t1 - t0,
            "initial_reverse_time_taken": t2 - t1,
            "recheck_forward_time_taken": t4 - t3,
            "recheck_reverse_time_taken": t5 - t4,
        }

        print(
            f"[{timestamp}] size={sol_size} SOL | "
            f"initial={initial_profit_lamports} ({initial_profit_pct:.6%}) | "
            f"recheck={recheck_profit_lamports} ({recheck_profit_pct:.6%}) | "
            f"net={net_estimated_lamports} | "
            f"net_positive={net_estimated_positive} | "
            f"decay={decay_lamports} | "
            f"survived_positive={survived_positive}"
        )

        return row

    except Exception as e:
        print(f"Error at size={sol_size} SOL: {e}")
        return None


def append_results(df: pd.DataFrame):
    # CSV append
    if os.path.exists(OUTPUT_CSV):
        df.to_csv(OUTPUT_CSV, mode="a", header=False, index=False)
    else:
        df.to_csv(OUTPUT_CSV, index=False)

    # Parquet append (via read + concat)
    if os.path.exists(OUTPUT_PARQUET):
        existing = pd.read_parquet(OUTPUT_PARQUET)
        combined = pd.concat([existing, df], ignore_index=True)
        combined.to_parquet(OUTPUT_PARQUET, index=False)
    else:
        df.to_parquet(OUTPUT_PARQUET, index=False)


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    print(f"Starting scheduled scan: {MAX_ITERATIONS} iterations, every {SCAN_INTERVAL_SEC} sec")
    print(f"Sizes: {TEST_SIZES_SOL}")

    all_rows = []

    for i in range(MAX_ITERATIONS):
        print(f"\n=== Iteration {i+1}/{MAX_ITERATIONS} ===")

        for size in TEST_SIZES_SOL:
            row = run_round_trip(size)
            if row:
                all_rows.append(row)

        if i < MAX_ITERATIONS - 1:
            time.sleep(SCAN_INTERVAL_SEC)

    if all_rows:
        df = pd.DataFrame(all_rows)
        append_results(df)

        print("\nDone. Results appended to:")
        print(f"- {OUTPUT_CSV}")
        print(f"- {OUTPUT_PARQUET}")
    else:
        print("\nNo valid rows collected.")
