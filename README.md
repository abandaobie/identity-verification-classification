# Classification artefacts — Cameroonian identity verification paper

Synthetic data generator, matching pipeline, and classifiers for detecting
duplicate and conflicting national identity card applications.

## Environment
- Python 3.13.9
- Scikit-learn 1.7.2, Pandas 2.3.3, NumPy 2.3.5, RapidFuzz 3.14.7, SciPy 1.10+

## Install
pip install -r code/requirements.txt

## Run one seed
python3 code/run_experiments_cameroon.py --seed 42 --output outputs_cm_seed_42

## Run all 10 seeds (42–51) and aggregate
bash code/run_all_seeds.sh

## Contents
- code/run_experiments_cameroon.py — full pipeline (synthetic data → features → RF/LR/rule → metrics)
- code/run_all_seeds.sh — 10-seed runner + aggregation
- code/requirements.txt
- results/outputs_cm_seed_N/ — per-seed outputs (regeneratable):
  - applications.csv — 9,600 synthetic identity records
  - candidate_pairs.csv — 4,800 pairs with extracted features
  - test_predictions.csv — RF, LR, rule-based predictions on the test split
  - metrics_by_task.csv — precision, recall, F1, FPR
  - feature_importance.csv — Random Forest feature importances
  - dataset_summary.json
- results/outputs_cm_seed_all/
  - metrics_all_seeds.csv
  - metrics_summary_10_seeds.csv — mean, SD, 95% CI over 10 seeds

## Note
Data is entirely synthetic. No real citizens' data was used.
