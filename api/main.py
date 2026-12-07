from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from src.config import ARTIFACTS, RAW_FEATURES
from src.validation import validate_frame

MODEL_PATH = ARTIFACTS / "final_pipeline.joblib"
app = FastAPI(title="Network Latency Breach Predictor", version="1.0.0")
model = None

class NetworkRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concurrent_sessions: int = Field(ge=20, le=1000)
    uplink_utilization: float = Field(ge=10, le=100)
    available_capacity: float = Field(gt=0, le=1000)
    packet_loss: float = Field(ge=0, le=8)
    background_traffic: float = Field(ge=0, le=300)
    access_point_load: float = Field(ge=10, le=100)
    redundancy_available: int = Field(ge=0, le=1)
    exam_session: int = Field(ge=0, le=1)

@app.on_event("startup")
def load_model():
    global model
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict")
def predict(record: NetworkRecord):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not trained. Run python -m src.train first.")
    frame = pd.DataFrame([record.model_dump()])[RAW_FEATURES]
    try:
        validate_frame(frame)
        prediction = int(model.predict(frame)[0])
        probability = float(model.predict_proba(frame)[0][1]) if hasattr(model, "predict_proba") else None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {
        "prediction": prediction,
        "result": "Latency Breach Risk" if prediction == 1 else "Network Stable",
        "breach_probability": probability
    }
