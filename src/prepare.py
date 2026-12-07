"""Create deterministic stratified 60/20/20 splits and reusable feature-store CSV."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import DATA_RAW, DATA_PROCESSED, RAW_FEATURES, TARGET, ID_COL
from .features import FeatureEngineer
from .validation import validate_frame

def prepare_one(path: Path, version: str):
    df = pd.read_csv(path)
    validate_frame(df)
    if len(df) != (800 if version == "V1" else 400):
        raise ValueError(f"{version} must contain exactly {800 if version == 'V1' else 400} records.")
    X = df[RAW_FEATURES]
    y = df[TARGET]
    train_idx, temp_idx = train_test_split(
        df.index, test_size=0.4, random_state=21, stratify=y
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, random_state=21, stratify=y.iloc[temp_idx]
    )
    split = pd.Series("train", index=df.index)
    split.loc[val_idx] = "validation"
    split.loc[test_idx] = "test"
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    # Feature-store table: derived features are deterministic and shared by train/inference.
    engineered = FeatureEngineer().fit_transform(X)
    store = pd.concat([df[[ID_COL, TARGET]], engineered], axis=1)
    store["data_version"] = version
    store["split"] = split
    store.to_csv(DATA_PROCESSED / f"feature_store_{version.lower()}.csv", index=False)
    for name, idx in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]:
        df.loc[idx].to_csv(DATA_PROCESSED / f"{version.lower()}_{name}.csv", index=False)
    print(f"{version}: train={len(train_idx)}, validation={len(val_idx)}, test={len(test_idx)}")

def main():
    prepare_one(DATA_RAW / "network_latency_v1.csv", "V1")
    prepare_one(DATA_RAW / "network_latency_v2.csv", "V2")

if __name__ == "__main__":
    main()
