from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

RAW_FEATURES = [
    "concurrent_sessions", "uplink_utilization", "available_capacity",
    "packet_loss", "background_traffic", "access_point_load",
    "redundancy_available", "exam_session"
]
TARGET = "latency_breach"
ID_COL = "record_id"
ENGINEERED_FEATURES = RAW_FEATURES + [
    "sessions_per_capacity", "traffic_pressure", "loss_capacity_interaction",
    "uplink_capacity_headroom"
]
