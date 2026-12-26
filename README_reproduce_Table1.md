# Reproducing Table 1 — Synthetic Cameroon duplicate/conflict classification

## Scope
This repository component reproduces the course-paper classification experiment only:
Random Forest, multinomial logistic regression, and the fixed rule baseline on synthetic
candidate pairs. It does not reproduce or claim to validate a production identity system.

## Data and split design
- 8,000 synthetic individuals and 9,600 application records (8,000 originals, 800 duplicate variants, 800 conflict variants).
- Person-level split is performed before anomaly injection, using 70%/15%/15% train/validation/test proportions.
- Candidate pairs are generated within each partition. Each test pair therefore contains people assigned to the test partition only.
- Each seed produces 4,800 pairs: 3,360 train, 720 validation, and 720 test.
- Each test split contains 120 DUPLICATE, 120 CONFLICT, and 480 NEGATIVE pairs.

## Scoring protocol
Models are trained as three-class classifiers (DUPLICATE, CONFLICT, NEGATIVE).
For duplicate scoring, DUPLICATE is positive and CONFLICT plus NEGATIVE are negative (120 positive, 600 negative; 720 total).
For conflict scoring, CONFLICT is positive and DUPLICATE plus NEGATIVE are negative (120 positive, 600 negative; 720 total).
For combined scoring, DUPLICATE plus CONFLICT are positive and NEGATIVE is negative (240 positive, 480 negative; 720 total).
All three methods are scored on the same test pairs within each seed.

## Reproduction
1. Use the Python environment and package versions documented in the manuscript/project.
2. Run `run_experiments_cameroon.py` separately for seeds 42 through 51, setting the script's `SEED` and output directory for each run.
3. Preserve each run's `test_predictions.csv` and `metrics_by_task.csv`.
4. Aggregate the ten per-seed metric files by task and method, reporting mean and standard deviation.
5. For the primary comparison, compute the combined-task F1 difference (Random Forest minus Rule-based) within each seed, then report the mean, SD, and two-sided paired t confidence interval across the ten differences.

## Existing archived outputs
The supplied results archive includes, for seeds 42–51, application records, labelled candidate pairs,
feature-augmented candidate pairs, test predictions, per-task metrics, feature importance, and dataset
summaries. It also includes `metrics_all_seeds.csv` and `metrics_summary_10_seeds.csv`.
Before submission, verify that the public repository at commit
`a3640f9d0eeeb508197df30a6690a27590336192` contains this README, the run script, all per-seed
predictions, confusion-matrix exports (or add them), and aggregate tables.
