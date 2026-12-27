# Spotter Freight Rate Prediction

A time-aware CatBoost regression solution for the Spotter freight-rate prediction assessment.

## Repository contents

- `train.py`: feature engineering, chronological backtesting, final model fitting, and prediction generation.
- `score.py`: the assessment scorer supplied with the challenge.
- `create_report.py`: builds the technical PDF report from local data and generated outputs.
- `validation_predictions.csv`: the completed 12,000-row submission file.
- `report.pdf`: validation methodology and December forecast report.
- `scorer_results/candidate_december.png` and `scorer_results/feature_importance.png`: generated visual outputs.
- `outputs/validation_metrics.json` and `outputs/feature_importance.csv`: model evaluation artifacts.

## Data setup

The assessment-provided CSV datasets are intentionally **not included** in this public repository. Place the four files supplied by Spotter in a local `data/` directory:

```text
data/
  train_test.csv
  validation.csv
  validation_predictions_template.csv
  december_chart_inputs.csv
```

Do not publish the supplied assessment datasets. The `.gitignore` excludes CSV files inside `data/`.

## Environment

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the solution

Run from the repository root after placing the four assessment CSVs in `data/`:

```bash
python train.py --data-dir data --output-dir outputs
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir scorer_results
python create_report.py
```

The training script runs two chronological validation folds, fits the final CatBoost model on all labelled development rows, writes `validation_predictions.csv` at the repository root, and writes model/evaluation artifacts to `outputs/`. December predictions are written to `outputs/december_predictions.csv`; the original assessment input file is left unchanged so the pipeline can be rerun safely.

## Modelling approach

The target is `posted_rate`. The target and `load_id` are excluded from the feature matrix. The model uses route and equipment categories, supplied coordinates, operational and great-circle distance, weight, and calendar features. `market_index` and `quote_signal` are excluded because they are not provided in the December scenario, preventing a train/serve feature mismatch.

CatBoost was selected for native categorical feature support, nonlinear modelling capacity, and handling of missing numerical values. Validation uses chronological walk-forward folds rather than a random split to better simulate prediction on future loads.

See `report.pdf` for the validation results, limitations, feature-importance summary, and fixed December scenario chart.
