"""API client demonstration (no Swagger UI): /health, 2 valid predictions, and 1 invalid request."""

import argparse
import json
import subprocess
import sys
import time
import httpx


VALID_NORMAL_PAYLOAD = {
    "record_id": "DEMO_NORMAL_01",
    "active_chargers": 4,
    "mean_charging_power": 28.5,
    "queued_vehicles": 1,
    "ambient_temperature": 23.0,
    "transformer_load": 32.0,
    "cooling_efficiency": 92.0,
    "solar_contribution": 95.0,
    "peak_tariff_period": 0,
}

VALID_CURTAILMENT_PAYLOAD = {
    "record_id": "DEMO_STRESS_02",
    "active_chargers": 22,
    "mean_charging_power": 82.0,
    "queued_vehicles": 16,
    "ambient_temperature": 43.5,
    "transformer_load": 84.0,
    "cooling_efficiency": 52.0,
    "solar_contribution": 8.0,
    "peak_tariff_period": 1,
}

INVALID_CHARGERS_PAYLOAD = {
    "record_id": "DEMO_INVALID_03",
    "active_chargers": 30,          # Invalid: outside 2-24
    "mean_charging_power": 50.0,
    "queued_vehicles": 5,
    "ambient_temperature": 30.0,
    "transformer_load": 55.0,
    "cooling_efficiency": 40.0,      # Invalid: outside 45-100%
    "solar_contribution": 40.0,
    "peak_tariff_period": 1,
}


def run_client_demo(base_url: str) -> dict:
    results = {}
    with httpx.Client(base_url=base_url, timeout=15.0) as client:
        # 1. Health check
        r_health = client.get("/health")
        results["health"] = {"status_code": r_health.status_code, "body": r_health.json()}
        print(f"GET /health -> HTTP {r_health.status_code}")
        print(json.dumps(r_health.json(), indent=2))

        # 2. Valid request #1 (Normal Operation expected)
        r_valid_1 = client.post("/predict", json=VALID_NORMAL_PAYLOAD)
        results["valid_1"] = {"status_code": r_valid_1.status_code, "body": r_valid_1.json()}
        print(f"\nPOST /predict (Valid #1: Low Demand) -> HTTP {r_valid_1.status_code}")
        print(json.dumps(r_valid_1.json(), indent=2))

        # 3. Valid request #2 (Curtailment Required expected)
        r_valid_2 = client.post("/predict", json=VALID_CURTAILMENT_PAYLOAD)
        results["valid_2"] = {"status_code": r_valid_2.status_code, "body": r_valid_2.json()}
        print(f"\nPOST /predict (Valid #2: Heatwave Peak) -> HTTP {r_valid_2.status_code}")
        print(json.dumps(r_valid_2.json(), indent=2))

        # 4. Invalid request (active_chargers=30, cooling_efficiency=40.0)
        r_invalid = client.post("/predict", json=INVALID_CHARGERS_PAYLOAD)
        results["invalid"] = {"status_code": r_invalid.status_code, "body": r_invalid.json()}
        print(f"\nPOST /predict (Invalid: chargers=30, cooling=40%) -> HTTP {r_invalid.status_code}")
        print(json.dumps(r_invalid.json(), indent=2))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Demonstrate FastAPI model serving via httpx client.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--spawn-server", action="store_true", help="Launch Uvicorn temporarily for demo")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()

    if args.spawn_server:
        base_url = f"http://127.0.0.1:{args.port}"
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", str(args.port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            for _ in range(40):
                try:
                    resp = httpx.get(f"{base_url}/health", timeout=1.0)
                    if resp.status_code == 200:
                        break
                except Exception:
                    time.sleep(0.25)
            else:
                raise RuntimeError("Uvicorn failed to become healthy in time.")
            run_client_demo(base_url)
        finally:
            proc.terminate()
            proc.wait(timeout=5)
    else:
        run_client_demo(args.base_url)


if __name__ == "__main__":
    main()
