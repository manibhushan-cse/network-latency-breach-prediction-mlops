"""Generate the exact synthetic V1 and V2 datasets required by SET 07."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def generate_version(n: int, seed: int, version: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Independent normalized draws a-h. V2 changes only a, b, e and c.
    a, b, c, d, e, f = (rng.uniform(0, 1, n) for _ in range(6))
    g = rng.binomial(1, 0.5, n)
    h = rng.binomial(1, 0.5, n)
    if version.upper() == "V2":
        a = rng.uniform(0.25, 1.0, n)
        b = rng.uniform(0.25, 1.0, n)
        e = rng.uniform(0.25, 1.0, n)
        c = rng.uniform(0.0, 0.75, n)

    sessions = np.rint(20 + a * (1000 - 20)).astype(int)
    uplink = 10 + b * (100 - 10)
    capacity = 100 + c * (1000 - 100)
    packet_loss = d * 8
    background = e * 300
    ap_load = 10 + f * (100 - 10)

    # Recompute normalized values from the physical, rounded measurements.
    an = (sessions - 20) / 980
    bn = (uplink - 10) / 90
    cn = (capacity - 100) / 900
    dn = packet_loss / 8
    en = background / 300
    fn = (ap_load - 10) / 90

    risk = (
        0.17 * an + 0.15 * bn + 0.11 * (1 - cn) + 0.15 * dn
        + 0.10 * en + 0.10 * fn + 0.07 * (1 - g) + 0.05 * h
        + 0.16 * an * bn
    )
    noise = rng.normal(0, 0.09, n)
    y = ((risk + noise) >= 0.55).astype(int)

    return pd.DataFrame({
        "record_id": [f"{version.lower()}_{i:04d}" for i in range(n)],
        "concurrent_sessions": sessions,
        "uplink_utilization": np.round(uplink, 4),
        "available_capacity": np.round(capacity, 4),
        "packet_loss": np.round(packet_loss, 4),
        "background_traffic": np.round(background, 4),
        "access_point_load": np.round(ap_load, 4),
        "redundancy_available": g.astype(int),
        "exam_session": h.astype(int),
        "latency_breach": y
    })

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="data/raw")
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    generate_version(800, 42, "V1").to_csv(out / "network_latency_v1.csv", index=False)
    generate_version(400, 43, "V2").to_csv(out / "network_latency_v2.csv", index=False)
    print(f"Created V1 (800 rows) and V2 (400 rows) in {out}")

if __name__ == "__main__":
    main()
