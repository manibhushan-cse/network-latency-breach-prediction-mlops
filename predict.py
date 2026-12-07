"""Batch inference: python predict.py --input input.csv --output predictions.csv"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from src.config import ARTIFACTS, RAW_FEATURES, ID_COL
from src.validation import validate_frame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV containing record_id and eight raw input fields")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    validate_frame(frame)
    model_path = ARTIFACTS / "final_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Model missing. Run python -m src.generate_data, prepare, and train first.")
    model = joblib.load(model_path)
    pred = model.predict(frame[RAW_FEATURES]).astype(int)
    result = pd.DataFrame({
        ID_COL: frame[ID_COL] if ID_COL in frame else [f"record_{i}" for i in range(len(frame))],
        "prediction": pred
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result)} predictions to {args.output}")

if __name__ == "__main__":
    main()
