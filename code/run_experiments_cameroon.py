#!/usr/bin/env python3
"""
Synthetic Cameroon identity application experiment.

Generates synthetic identity applications using hand-written Cameroonian
name lists, constructs candidate pairs including an attempt at hard
different-person negatives, performs a person-level 70/15/15 split, and
compares Random Forest with deterministic rules and multinomial logistic
regression across:
  (1) duplicate detection,
  (2) conflict detection,
  (3) combined anomaly detection.

All records are synthetic and for research demonstration only.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rapidfuzz.fuzz import ratio
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


# --------------------------- Configuration ---------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run synthetic Cameroonian identity-application experiments."
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for this experiment run.")
    parser.add_argument("--output", type=Path, default=Path("outputs"),
                        help="Directory for this run's output files.")
    return parser.parse_args()


N_PEOPLE = 8_000
N_DUPLICATES = 800
N_CONFLICTS = 800
TRAIN_FRAC = 0.70
VALIDATION_FRAC = 0.15
TEST_FRAC = 0.15

REGIONS = [
    "Adamawa", "Centre", "East", "Far North", "Littoral",
    "North", "Northwest", "South", "Southwest", "West"
]
LABELS = ["DUPLICATE", "CONFLICT", "NEGATIVE"]

FEATURE_COLUMNS = [
    "first_name_similarity", "last_name_similarity", "full_name_similarity",
    "dob_exact", "dob_difference_days", "region_match",
    "id_exact", "id_edit_distance", "id_similarity", "missing_fields",
]


# --------------------------- Name pools ---------------------------

FIRST_NAMES = [
    "Jean", "Paul", "Pierre", "Emmanuel", "François",
    "Samuel", "David", "Patrick", "Alain", "Serge",
    "Christian", "Joseph", "Michel", "André", "Eric",
    "Arnaud", "Thierry", "Fabrice", "Brice", "Cedric",
    "Achille", "Boris", "Landry", "Pascal", "Hervé",
    "Mireille", "Chantal", "Marie", "Françoise", "Grace",
    "Esther", "Alice", "Ruth", "Carine", "Sandrine",
    "Brigitte", "Nadine", "Clarisse", "Solange", "Joséphine",
    "Aïcha", "Fatima", "Hawa", "Mariam", "Aboubakar",
    "Ibrahim", "Moussa", "Oumar", "Adama", "Amadou",
    "Bello", "Boubacar", "Hamza", "Salif", "Youssouf",
    "Fru", "Tanyi", "Achu", "Neba", "Nkem",
    "Manka", "Fomunyam", "Tita", "Ndifon", "Asong",
    "Nfor", "Fon", "Mbah", "Tchou", "Nana",
    "Mefire", "Bakam", "Yong", "Mendouga", "Bessong",
    "Abanda", "Onana", "Owona", "Mekongo", "Ndongo",
    "Mbianda", "Moukouri", "Tchouamo", "Nde", "Nkwenti",
    "Tambe", "Nsom", "Nforchu", "Mbunwe", "Ngwa",
]

LAST_NAMES = [
    "Ngono", "Mbarga", "Etoa", "Mballa", "Njoya",
    "Fotso", "Kamdem", "Fongang", "Tchoumi", "Talla",
    "Ndam", "Nchout", "Ekambi", "Moukoko", "Biya",
    "Atangana", "Abena", "Belinga", "Essomba", "Manga",
    "Muna", "Fru", "Fon", "Tanyi", "Achu",
    "Neba", "Nkem", "Bate", "Ndifon", "Asong",
    "Oben", "Mbah", "Tita", "Fomunyam", "Fonkou",
    "Tchaptchet", "Nkom", "Tchana", "Kengne", "Tchinda",
    "Njoh", "Ngongang", "Simo", "Djoum", "Mefire",
    "Bakam", "Mabou", "Yong", "Mendouga", "Bessong",
    "Abanda", "Onana", "Owona", "Mekongo", "Ewondo",
    "Ndongo", "Mbianda", "Moukouri", "Tchouamo", "Nana",
    "Tchuente", "Mbang", "Nde", "Nkwenti", "Tambe",
    "Nsom", "Nforchu", "Mbunwe", "Ngwa", "Njikam",
    "Nchinda", "Nsame", "Fai", "Tchoukeu", "Momo",
    "Ndzana", "Nlend", "Nlong", "Nzie", "Tchamda",
    "Tchoua", "Nkou", "Mawamba", "Nwaha", "Nji",
    "Biloa", "Mbe", "Nono", "Nkoum",
]


# --------------------------- Utilities ---------------------------

def generate_synthetic_name():
    return random.choice(FIRST_NAMES), random.choice(LAST_NAMES)


def generate_synthetic_dob():
    start = date(1951, 1, 1)
    end = date(2008, 12, 31)
    days = (end - start).days
    return (start + timedelta(days=random.randint(0, days))).strftime("%Y-%m-%d")


def normalize(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def safe_ratio(a: object, b: object) -> float:
    aa, bb = normalize(a), normalize(b)
    if not aa or not bb:
        return 0.0
    return ratio(aa, bb) / 100.0


def make_id(number: int) -> str:
    return f"CM{number:08d}"


def random_typo(text: str) -> str:
    if len(text) < 4:
        return text
    chars = list(text)
    operation = random.choice(["delete", "swap", "replace"])
    i = random.randrange(1, len(chars) - 1)
    if operation == "delete":
        del chars[i]
    elif operation == "swap":
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    else:
        chars[i] = random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    return "".join(chars)


def shift_date(date_string: str, days: int) -> str:
    d = pd.Timestamp(date_string) + pd.Timedelta(days=days)
    return d.strftime("%Y-%m-%d")


# --------------------------- 1. Generate originals ---------------------------

def generate_originals() -> pd.DataFrame:
    rows = []
    for person_id in range(N_PEOPLE):
        first, last = generate_synthetic_name()
        rows.append({
            "person_id": person_id,
            "application_id": f"APP_{person_id + 1:06d}",
            "first_name": first,
            "last_name": last,
            "date_of_birth": generate_synthetic_dob(),
            "region": random.choice(REGIONS),
            "identity_number": make_id(person_id + 1),
            "record_type": "ORIGINAL",
            "true_person_id": person_id,
        })
    return pd.DataFrame(rows)


# --------------------------- 2. Inject anomalies ---------------------------

def create_duplicate(original: pd.Series, duplicate_number: int) -> dict:
    first, last = original["first_name"], original["last_name"]
    if random.random() < 0.55:
        first = random_typo(first)
    else:
        last = random_typo(last)
    dob = original["date_of_birth"]
    identity_number = original["identity_number"]
    region = original["region"]
    if random.random() < 0.22:
        dob = shift_date(dob, random.choice([-2, -1, 1, 2]))
    if random.random() < 0.12:
        identity_number = random_typo(identity_number)
    if random.random() < 0.10:
        region = None
    if random.random() < 0.08:
        first = None
    if random.random() < 0.08:
        last = None
    return {
        "person_id": int(original["person_id"]),
        "application_id": f"DUP_{duplicate_number:04d}",
        "first_name": first,
        "last_name": last,
        "date_of_birth": dob,
        "region": region,
        "identity_number": identity_number,
        "record_type": "DUPLICATE_INJECTED",
        "true_person_id": int(original["person_id"]),
    }


def create_conflict(original: pd.Series, conflict_number: int) -> dict:
    row = original.to_dict()
    pattern = conflict_number % 3
    if pattern == 0:
        row["date_of_birth"] = shift_date(
            original["date_of_birth"], random.choice([-730, -365, 365, 730])
        )
    elif pattern == 1:
        row["identity_number"] = make_id(N_PEOPLE + conflict_number + 1)
    else:
        row["region"] = random.choice([r for r in REGIONS if r != original["region"]])
    if random.random() < 0.35:
        extra = random.choice(["name", "dob", "id", "region"])
        if extra == "name":
            row["first_name"] = random_typo(str(original["first_name"]))
        elif extra == "dob":
            row["date_of_birth"] = shift_date(
                str(row["date_of_birth"]), random.choice([-3, -1, 1, 3])
            )
        elif extra == "id":
            row["identity_number"] = random_typo(str(original["identity_number"]))
        else:
            row["region"] = random.choice([r for r in REGIONS if r != original["region"]])
    row.update({
        "person_id": int(original["person_id"]),
        "application_id": f"CON_{conflict_number:04d}",
        "record_type": "CONFLICT_INJECTED",
        "true_person_id": int(original["person_id"]),
    })
    return row


def generate_applications(originals, split_map):
    injected = []
    duplicate_number = 0
    conflict_number = 0
    original_by_person = originals.set_index("person_id", drop=False)
    for split in ["train", "validation", "test"]:
        ids = sorted(split_map[split])
        n_each = int(round(len(ids) * 0.10))
        duplicate_people = random.sample(ids, n_each)
        remaining = [pid for pid in ids if pid not in set(duplicate_people)]
        conflict_people = random.sample(remaining, n_each)
        for pid in duplicate_people:
            duplicate_number += 1
            injected.append(create_duplicate(original_by_person.loc[pid], duplicate_number))
        for pid in conflict_people:
            conflict_number += 1
            injected.append(create_conflict(original_by_person.loc[pid], conflict_number))
    return pd.concat([originals, pd.DataFrame(injected)], ignore_index=True)


# --------------------------- 3. Person-level split ---------------------------

def split_people(originals):
    person_ids = originals["person_id"].to_numpy()
    train_ids, temp_ids = train_test_split(
        person_ids, train_size=TRAIN_FRAC, random_state=SEED, shuffle=True
    )
    val_relative = VALIDATION_FRAC / (VALIDATION_FRAC + TEST_FRAC)
    val_ids, test_ids = train_test_split(
        temp_ids, train_size=val_relative, random_state=SEED, shuffle=True
    )
    return {
        "train": set(map(int, train_ids)),
        "validation": set(map(int, val_ids)),
        "test": set(map(int, test_ids)),
    }


# --------------------------- 4. Candidate pairs ---------------------------

def pair_record(a, b, label, split):
    return {
        "application_id_a": a["application_id"],
        "application_id_b": b["application_id"],
        "person_id_a": int(a["true_person_id"]),
        "person_id_b": int(b["true_person_id"]),
        "label": label,
        "split": split,
    }


def generate_pairs(applications, originals, split_map):
    app_by_person = {int(pid): g.copy() for pid, g in applications.groupby("true_person_id")}
    original_by_person = originals.set_index("person_id", drop=False)
    rows = []
    for split, ids in split_map.items():
        for pid in sorted(ids):
            group = app_by_person[pid]
            orig = original_by_person.loc[pid]
            for _, app in group.iterrows():
                if app["record_type"] == "DUPLICATE_INJECTED":
                    rows.append(pair_record(orig, app, "DUPLICATE", split))
                elif app["record_type"] == "CONFLICT_INJECTED":
                    rows.append(pair_record(orig, app, "CONFLICT", split))
        ids_list = sorted(ids)
        target_negatives = int(round(len(ids_list) * 0.4))
        hard_target = int(round(target_negatives * 0.35))
        hard_candidates = {}
        attempts = 0
        max_attempts = max(target_negatives * 100, 20_000)
        while len(hard_candidates) < hard_target and attempts < max_attempts:
            attempts += 1
            p1, p2 = random.sample(ids_list, 2)
            a = original_by_person.loc[p1]
            b = original_by_person.loc[p2]
            name_sim = safe_ratio(a["first_name"] + " " + a["last_name"],
                                  b["first_name"] + " " + b["last_name"])
            same_dob = str(a["date_of_birth"]) == str(b["date_of_birth"])
            score = max(name_sim, 0.75 if same_dob else 0.0)
            if score >= 0.45:
                key = tuple(sorted((int(p1), int(p2))))
                hard_candidates[key] = (score, a, b)
        hard_sorted = sorted(hard_candidates.values(), key=lambda x: x[0], reverse=True)
        negative_pairs = [(a, b) for _, a, b in hard_sorted[:hard_target]]
        seen = {tuple(sorted((int(a["person_id"]), int(b["person_id"])))) for a, b in negative_pairs}
        attempts = 0
        while len(negative_pairs) < target_negatives and attempts < target_negatives * 50:
            attempts += 1
            p1, p2 = random.sample(ids_list, 2)
            key = tuple(sorted((int(p1), int(p2))))
            if key in seen:
                continue
            seen.add(key)
            negative_pairs.append((original_by_person.loc[p1], original_by_person.loc[p2]))
        if len(negative_pairs) < target_negatives:
            raise RuntimeError(f"Could not construct enough negative pairs for {split}")
        for a, b in negative_pairs:
            rows.append(pair_record(a, b, "NEGATIVE", split))
    return pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)


# --------------------------- 5. Features ---------------------------

def levenshtein_distance(a, b):
    a, b = normalize(a), normalize(b)
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(current[j-1]+1, previous[j]+1, previous[j-1]+(ca != cb)))
        previous = current
    return previous[-1]


def build_feature_row(a, b):
    first_sim = safe_ratio(a["first_name"], b["first_name"])
    last_sim = safe_ratio(a["last_name"], b["last_name"])
    full_a = f'{a["first_name"]} {a["last_name"]}'
    full_b = f'{b["first_name"]} {b["last_name"]}'
    full_sim = safe_ratio(full_a, full_b)
    try:
        dob_a = pd.Timestamp(a["date_of_birth"])
        dob_b = pd.Timestamp(b["date_of_birth"])
        dob_diff = abs((dob_a - dob_b).days)
        dob_exact = int(dob_diff == 0)
    except Exception:
        dob_diff, dob_exact = 99999, 0
    id_a, id_b = str(a["identity_number"]), str(b["identity_number"])
    id_dist = levenshtein_distance(id_a, id_b)
    fields_a = [a["first_name"], a["last_name"], a["date_of_birth"], a["region"], a["identity_number"]]
    fields_b = [b["first_name"], b["last_name"], b["date_of_birth"], b["region"], b["identity_number"]]
    missing = sum(1 for x, y in zip(fields_a, fields_b)
                  if pd.isna(x) or pd.isna(y) or str(x).strip() == "" or str(y).strip() == "")
    return {
        "first_name_similarity": first_sim,
        "last_name_similarity": last_sim,
        "full_name_similarity": full_sim,
        "dob_exact": dob_exact,
        "dob_difference_days": dob_diff,
        "region_match": int(str(a["region"]) == str(b["region"])),
        "id_exact": int(normalize(id_a) == normalize(id_b)),
        "id_edit_distance": id_dist,
        "id_similarity": safe_ratio(id_a, id_b),
        "missing_fields": missing,
    }


def attach_features(pairs, applications):
    app_lookup = applications.set_index("application_id")
    feature_rows = []
    for _, pair in pairs.iterrows():
        a = app_lookup.loc[pair["application_id_a"]]
        b = app_lookup.loc[pair["application_id_b"]]
        feature_rows.append(build_feature_row(a, b))
    return pd.concat([pairs.reset_index(drop=True), pd.DataFrame(feature_rows)], axis=1)


# --------------------------- 6. Rule-based baseline ---------------------------

def rule_predict(row):
    name_sim = float(row["full_name_similarity"])
    dob_exact = int(row["dob_exact"])
    id_exact = int(row["id_exact"])
    region_match = int(row["region_match"])
    if id_exact and not dob_exact:
        return "CONFLICT"
    if name_sim >= 0.95 and dob_exact and not id_exact:
        return "CONFLICT"
    if name_sim >= 0.90 and id_exact and dob_exact and not region_match:
        return "CONFLICT"
    if id_exact and dob_exact:
        return "DUPLICATE"
    if name_sim >= 0.95 and dob_exact:
        return "DUPLICATE"
    if name_sim >= 0.90 and dob_exact and region_match:
        return "DUPLICATE"
    return "NEGATIVE"


# --------------------------- 7. Metrics and main ---------------------------

def binary_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    print("1/7 Generating original Cameroonian synthetic individuals...")
    originals = generate_originals()

    print("2/7 Splitting individuals before anomaly injection...")
    split_map = split_people(originals)

    print("3/7 Injecting duplicates and conflicts within each split...")
    applications = generate_applications(originals, split_map)
    applications.to_csv(OUT / "applications.csv", index=False)

    print("4/7 Constructing candidate pairs...")
    pairs = generate_pairs(applications, originals, split_map)
    pairs.to_csv(OUT / "candidate_pairs_labels.csv", index=False)

    print("5/7 Extracting pairwise features...")
    dataset = attach_features(pairs, applications)
    dataset.to_csv(OUT / "candidate_pairs.csv", index=False)

    train = dataset[dataset["split"] == "train"].copy()
    validation = dataset[dataset["split"] == "validation"].copy()
    test = dataset[dataset["split"] == "test"].copy()

    encoder = LabelEncoder()
    encoder.fit(LABELS)
    y_train = encoder.transform(train["label"])

    print("6/7 Training Random Forest and multinomial Logistic Regression...")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=15,
        min_samples_split=2, min_samples_leaf=1,
        class_weight="balanced", random_state=SEED, n_jobs=-1,
    )
    rf.fit(train[FEATURE_COLUMNS], y_train)

    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced",
                           C=1.0, random_state=SEED),
    )
    lr.fit(train[FEATURE_COLUMNS], y_train)

    val_pred = encoder.inverse_transform(rf.predict(validation[FEATURE_COLUMNS]))
    val_accuracy = accuracy_score(validation["label"], val_pred)

    print("7/7 Predicting test set and running rule baseline...")
    rf_test_pred = encoder.inverse_transform(rf.predict(test[FEATURE_COLUMNS]))
    lr_test_pred = encoder.inverse_transform(lr.predict(test[FEATURE_COLUMNS]))
    rule_test_pred = test.apply(rule_predict, axis=1).to_numpy()

    prediction_output = test[
        ["application_id_a", "application_id_b", "person_id_a", "person_id_b", "label", "split"]
    ].copy()
    prediction_output["random_forest_prediction"] = rf_test_pred
    prediction_output["logistic_regression_prediction"] = lr_test_pred
    prediction_output["rule_based_prediction"] = rule_test_pred
    prediction_output.to_csv(OUT / "test_predictions.csv", index=False)

    task_specs = [
        ("Duplicate detection", {"DUPLICATE"}),
        ("Conflict detection", {"CONFLICT"}),
        ("Combined anomaly detection", {"DUPLICATE", "CONFLICT"}),
    ]
    all_metrics = []
    for task_name, positive in task_specs:
        y_true = test["label"].isin(positive).astype(int).to_numpy()
        for method, preds in [
            ("Random Forest", rf_test_pred),
            ("Logistic Regression", lr_test_pred),
            ("Rule-based", rule_test_pred),
        ]:
            y_pred = np.isin(preds, list(positive)).astype(int)
            m = binary_metrics(y_true, y_pred)
            m.update({"task": task_name, "method": method})
            all_metrics.append(m)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(OUT / "metrics_by_task.csv", index=False)

    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance.to_csv(OUT / "feature_importance.csv", index=False)

    summary = {
        "seed": SEED,
        "name_pool": "Cameroonian (88 first names, 88 last names, illustrative)",
        "original_people": N_PEOPLE,
        "duplicate_applications_injected": N_DUPLICATES,
        "conflicting_applications_injected": N_CONFLICTS,
        "total_applications": int(len(applications)),
        "total_candidate_pairs": int(len(dataset)),
        "validation_three_class_accuracy": float(val_accuracy),
    }
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Applications: {len(applications):,}")
    print(f"Candidate pairs: {len(dataset):,}")
    print(f"Validation 3-class accuracy: {val_accuracy:.4f}")
    print(metrics_df[["task", "method", "precision", "recall", "f1",
                      "false_positive_rate", "accuracy"]].to_string(index=False))
    print(f"\nFiles saved in: {OUT.resolve()}")


if __name__ == "__main__":
    ARGS = parse_args()
    SEED = ARGS.seed
    OUT = ARGS.output
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    main()
