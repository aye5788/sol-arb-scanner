import subprocess
import sys
from datetime import datetime, timezone

# =========================
# CONFIG
# =========================
STEPS = [
    ("Build Decision Features", "src/build_decision_features.py"),
    ("Probe Routes", "src/probe_routes.py"),
    ("Build Confirmation Summary", "src/build_confirmation_summary.py"),
]


# =========================
# HELPERS
# =========================
def run_step(step_name, script_path):
    print("\n" + "=" * 80)
    print(f"STARTING: {step_name}")
    print(f"SCRIPT: {script_path}")
    print("=" * 80)

    try:
        result = subprocess.run(
            [sys.executable, script_path],
            check=True,
            text=True
        )
        print(f"\n✅ SUCCESS: {step_name}")
        return True

    except subprocess.CalledProcessError as e:
        print(f"\n❌ FAILED: {step_name}")
        print(f"Exit code: {e.returncode}")
        return False

    except Exception as e:
        print(f"\n❌ ERROR: {step_name}")
        print(str(e))
        return False


# =========================
# MAIN
# =========================
def main():
    start_ts = datetime.now(timezone.utc)

    print("=" * 80)
    print("SOL ARB PIPELINE START")
    print(f"UTC Start Time: {start_ts.isoformat()}")
    print("=" * 80)

    results = []

    for step_name, script_path in STEPS:
        ok = run_step(step_name, script_path)
        results.append((step_name, ok))

        if not ok:
            print("\nPipeline halted due to failure.")
            break

    end_ts = datetime.now(timezone.utc)

    print("\n" + "=" * 80)
    print("PIPELINE SUMMARY")
    print("=" * 80)

    for step_name, ok in results:
        status = "SUCCESS" if ok else "FAILED"
        print(f"{step_name}: {status}")

    print("-" * 80)
    print(f"UTC End Time: {end_ts.isoformat()}")
    print(f"Duration: {end_ts - start_ts}")
    print("=" * 80)

    if all(ok for _, ok in results):
        print("PIPELINE COMPLETE")
    else:
        print("PIPELINE INCOMPLETE")


if __name__ == "__main__":
    main()
