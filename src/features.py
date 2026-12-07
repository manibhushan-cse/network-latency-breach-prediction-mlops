"""Single source of truth for deterministic training and inference features."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "concurrent_sessions", "uplink_utilization", "available_capacity",
    "packet_loss", "background_traffic", "access_point_load",
    "redundancy_available", "exam_session"
]
DERIVED_FEATURES = [
    "sessions_per_capacity", "traffic_pressure", "loss_capacity_interaction",
    "uplink_capacity_headroom"
]
MODEL_FEATURES = RAW_FEATURES + DERIVED_FEATURES

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds useful load/capacity interactions; never uses target or simulation risk."""
    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_in_)
        out = frame[RAW_FEATURES].copy()
        capacity = out["available_capacity"].clip(lower=1)
        out["sessions_per_capacity"] = out["concurrent_sessions"] / capacity
        out["traffic_pressure"] = (
            out["background_traffic"] + out["uplink_utilization"] * 3.0
        ) / capacity
        out["loss_capacity_interaction"] = out["packet_loss"] * (1000.0 / capacity)
        out["uplink_capacity_headroom"] = (
            out["available_capacity"] * (1 - out["uplink_utilization"] / 100.0)
        )
        return out[MODEL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(MODEL_FEATURES, dtype=object)
