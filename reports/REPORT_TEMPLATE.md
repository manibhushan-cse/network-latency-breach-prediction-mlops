# SET 07 Experiment Report

## Objective and target definition
Predict latency_breach for the next 15-minute interval using synthetic network telemetry.

## Architecture
Data generator → versioned raw CSVs → deterministic split → feature engineering → train-only preprocessing → candidate models/tuning → validation selection → locked test evaluation → frozen sklearn pipeline → FastAPI/batch prediction.

## Dataset summary
| Version | Rows | Seed | Train | Validation | Locked test |
|---|---:|---:|---:|---:|---:|
| V1 | 800 | 42 | 480 | 160 | 160 |
| V2 | 400 | 43 | 240 | 80 | 80 |

## Feature engineering
Explain the four derived features in `src/features.py`. The target and latent noise are excluded.

## Experiments and results
Paste `artifacts/validation_model_comparison.csv` and `artifacts/locked_test_results.csv` tables here. Explain why validation macro-F1 selected the winner.

## MLflow evidence
Insert screenshots of experiment runs, parameters, metrics and model artifacts.

## Workflow and CI evidence
Insert Prefect flow run screenshot and GitHub Actions successful run screenshot.

## API evidence
Paste outputs for two valid requests and one invalid request (HTTP 422).

## Limitations
Synthetic labels encode a known score/noise process. Results are not proof of real-world latency performance.
