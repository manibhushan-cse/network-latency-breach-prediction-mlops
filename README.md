# SET 07 — Predicting Network Latency Breaches During Online Examinations

End-to-end reproducible MLOps experiment. The model predicts whether the next 15-minute network window will breach the service latency limit. The synthetic label is generated from the specified risk-score rule plus independent Gaussian noise; it is a teaching proxy, not a measured latency SLA.

## 1. Windows setup

Open this folder in VS Code. Use Python 3.10 or 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Run the complete workflow

From the repository root:

```powershell
python -m src.generate_data
python -m src.prepare
python -m src.train
```

Or orchestrate the same three stages with Prefect:
```powershell
python -m src.flow
```

Generated data:
- `data/raw/network_latency_v1.csv` — 800 rows, seed 42
- `data/raw/network_latency_v2.csv` — 400 rows, seed 43
- `data/processed/` — deterministic stratified train/validation/test partitions and reusable feature-store CSVs
- `artifacts/` — frozen selected pipeline, logistic baseline, validation comparison, locked-test results and metadata

The 60/20/20 split is performed separately for each version using seed 21. Model selection is based only on pooled validation macro-F1. The test sets are read only after the winner is selected and saved.

## 3. Feature store and preprocessing

`src/features.py` is the single feature-transformation implementation used inside the serialized sklearn pipeline at both training and inference. It adds:
- `sessions_per_capacity`
- `traffic_pressure`
- `loss_capacity_interaction`
- `uplink_capacity_headroom`

These are deterministic functions of permitted raw predictors. No target, latent noise, or full simulation risk equation is used as a feature. Scaling and imputation are fitted within the pipeline on training rows only. `feature_store_v1.csv` and `feature_store_v2.csv` persist reusable transformed features and split/version metadata.

## 4. MLflow

Training logs candidate parameters, data versions, validation metrics and confusion matrices to MLflow when installed. To inspect:
```powershell
mlflow ui --backend-store-uri ./mlruns
```
Then open `http://127.0.0.1:5000`. If you want a central tracking server, set `MLFLOW_TRACKING_URI` before training. The locally saved `artifacts/` remain the authoritative frozen submission artifact. Register the selected model in a configured MLflow Model Registry if your tracking backend supports registry operations; local file-backed MLflow may not support model registry in all versions.

## 5. API serving (FastAPI)

Train first, then start the service:
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Health check (PowerShell):
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Two valid predictions using a real API client (PowerShell `Invoke-RestMethod`, not Swagger):
```powershell
$body1 = @{
  concurrent_sessions=850; uplink_utilization=88; available_capacity=250
  packet_loss=5.5; background_traffic=240; access_point_load=90
  redundancy_available=0; exam_session=1
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body1

$body2 = @{
  concurrent_sessions=100; uplink_utilization=25; available_capacity=900
  packet_loss=0.2; background_traffic=20; access_point_load=20
  redundancy_available=1; exam_session=0
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body2
```

Invalid request (must return HTTP 422):
```powershell
$bad = @{
  concurrent_sessions=400; uplink_utilization=60; available_capacity=0
  packet_loss=9; background_traffic=100; access_point_load=50
  redundancy_available=1; exam_session=1
} | ConvertTo-Json
try {
  Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $bad
} catch {
  $_.Exception.Response.StatusCode
}
```

Responses include `prediction` (0/1), `result` (`Network Stable` or `Latency Breach Risk`) and breach probability. Input validation explicitly rejects packet loss outside 0–8% and non-positive capacity.

## 6. Batch prediction

Prepare a CSV with `record_id` (optional) and all eight physical input columns. Target must not be present or is ignored. Run:
```powershell
python predict.py --input sample_input.csv --output predictions.csv
```
Output columns are exactly `record_id,prediction`, with classification values 0 or 1.

## 7. Tests and CI

```powershell
pytest -q
```
GitHub Actions runs data generation, split/feature preparation and pytest on pushes and pull requests. Tests include valid input and invalid packet-loss/capacity cases. `tests/test_api.py` also checks the API rejects an invalid request.

## 8. GitHub submission

Create a new GitHub repository, then from this directory:
```powershell
git init
git add .
git commit -m "Complete SET 07 network latency MLOps experiment"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Do not edit `artifacts/final_pipeline.joblib` after final evaluation; it is the frozen model used by the API and `predict.py`. Include your actual MLflow screenshots, CI run screenshot, and API terminal outputs in `reports/evidence/` before submission. Never claim screenshots or a remote GitHub push happened unless you performed them.

## Important reproducibility notes

- `record_id` is never a model feature.
- Synthetic Gaussian label noise is not saved as a column.
- V1 and V2 use independent random generators with the specified seeds.
- V2 changes only the normalized draws specified in the experiment.
- The feature engineering equations are deliberately separate from the label-generation risk equation.
- The final test metrics are for the specified synthetic distribution; they do not establish real campus network performance. Real deployment needs measured telemetry and a defined latency threshold/15-minute aggregation protocol.
"# network-latency-breach-prediction-mlops" 
