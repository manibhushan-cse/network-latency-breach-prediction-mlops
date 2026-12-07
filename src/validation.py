"""Strict input validation shared by batch prediction and API serving."""
import pandas as pd
from .config import RAW_FEATURES

def validate_frame(frame: pd.DataFrame) -> None:
    missing = [c for c in RAW_FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    numeric = frame[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("All network input fields must be numeric and non-null.")
    if not numeric["packet_loss"].between(0, 8).all():
        raise ValueError("packet_loss must be within 0 to 8 percent.")
    if not (numeric["available_capacity"] > 0).all():
        raise ValueError("available_capacity must be positive.")
    ranges = {
        "concurrent_sessions": (20, 1000),
        "uplink_utilization": (10, 100),
        "background_traffic": (0, 300),
        "access_point_load": (10, 100),
        "redundancy_available": (0, 1),
        "exam_session": (0, 1),
    }
    for col, (lo, hi) in ranges.items():
        if not numeric[col].between(lo, hi).all():
            raise ValueError(f"{col} must be within {lo} and {hi}.")
    for col in ["redundancy_available", "exam_session"]:
        if not numeric[col].isin([0, 1]).all():
            raise ValueError(f"{col} must be binary (0 or 1).")
