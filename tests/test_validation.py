import pandas as pd
import pytest
from src.config import RAW_FEATURES
from src.validation import validate_frame

GOOD = {
    "concurrent_sessions": 400, "uplink_utilization": 60,
    "available_capacity": 500, "packet_loss": 2,
    "background_traffic": 100, "access_point_load": 50,
    "redundancy_available": 1, "exam_session": 1
}

def test_valid_record_passes():
    validate_frame(pd.DataFrame([GOOD]))

@pytest.mark.parametrize("field,value", [
    ("packet_loss", 8.1), ("packet_loss", -0.1),
    ("available_capacity", 0), ("available_capacity", -10)
])
def test_invalid_packet_loss_or_capacity_rejected(field, value):
    bad = GOOD.copy()
    bad[field] = value
    with pytest.raises(ValueError):
        validate_frame(pd.DataFrame([bad]))
