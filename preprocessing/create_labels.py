"""Create the label table of the baseline from the BIG-MRI clinical table.

The clinical table has one row per lesion. This script writes one row per
patient: her baseline exam, with the 2-year and 5-year labels, the time to
cancer, the follow-up time, and the data split.

- Baseline: the first exam of the patient with cancer_present = 0. An exam
  with cancer present cannot be the baseline, so a patient whose first exam
  shows cancer gets her next cancer-free exam. Patients with a previous
  breast cancer are kept if they are cancer-free at the baseline.
- Cancer: the first recorded breast cancer after the baseline, that is the
  earlier of a Cancer Detection Date after the baseline date and the date of
  a later exam with cancer present. A recurrence and a new primary cancer
  both count.
- Labels: 1 if the cancer is at most 2 (or 5) years after the baseline, the
  boundary included; otherwise 0. A patient without a recorded cancer after
  the baseline is negative at both horizons, whatever her follow-up (an
  assumption of the dataset).
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


DAYS_PER_YEAR = 365.25
HORIZONS = {"label_2y": 2, "label_5y": 5}  # Label column and horizon in years
TEST_FRACTION = 0.2  # Fraction of the patients in the independent test set
FOLDS = 4  # Cross-validation folds for the remaining patients


def read_clinical(clinical_path):
    """Read the clinical table. Return one row per exam, sorted by patient and
    date, and the diagnosis dates of every patient."""
    clinical = pd.read_excel(clinical_path)
    clinical["exam_date"] = pd.to_datetime(clinical["exam_date"], format="%Y-%m-%d")
    # A missing diagnosis date is written as "not provided" and becomes empty.
    clinical["cancer_date"] = pd.to_datetime(
        clinical["Cancer Detection Date"], format="%Y-%m-%d", errors="coerce"
    )

    exams = (
        clinical.groupby("exam_folder")
        .agg(
            patient_id=("release_id", "first"),
            exam_date=("exam_date", "first"),
            cancer_present=("cancer_present", "max"),
        )
        .reset_index()
        .rename(columns={"exam_folder": "exam_id"})
        .sort_values(["patient_id", "exam_date"])
        .reset_index(drop=True)
    )
    diagnosis_dates = (
        clinical.dropna(subset=["cancer_date"])
        .groupby("release_id")["cancer_date"]
        .apply(lambda dates: sorted(set(dates)))
        .to_dict()
    )
    return exams, diagnosis_dates


def baseline_labels(exams, diagnosis_dates):
    """Return one row per patient with a baseline exam, and the patients
    without one (every exam has cancer present)."""
    rows, no_baseline = [], []
    for patient, patient_exams in exams.groupby("patient_id"):
        cancer_free = patient_exams[patient_exams["cancer_present"] == 0]
        if cancer_free.empty:
            no_baseline.append(patient)
            continue
        baseline = cancer_free.iloc[0]
        baseline_date = baseline["exam_date"]

        # First recorded cancer after the baseline: a diagnosis date after the
        # baseline date, or a later exam with cancer present.
        later = patient_exams["exam_date"] > baseline_date
        cancer_dates = [
            date for date in diagnosis_dates.get(patient, []) if date > baseline_date
        ]
        cancer_dates += list(
            patient_exams.loc[later & (patient_exams["cancer_present"] == 1), "exam_date"]
        )
        days_to_cancer = (min(cancer_dates) - baseline_date).days if cancer_dates else None
        days_to_last_exam = (patient_exams["exam_date"].max() - baseline_date).days

        row = {"patient_id": patient, "exam_id": baseline["exam_id"]}
        for column, years in HORIZONS.items():
            row[column] = int(
                days_to_cancer is not None and days_to_cancer <= years * DAYS_PER_YEAR
            )
        # Time from the baseline to cancer, in years. Empty if there is no cancer.
        row["years_to_cancer"] = (
            round(days_to_cancer / DAYS_PER_YEAR, 3) if days_to_cancer is not None else None
        )
        # Time from the baseline to the last exam of the patient, in years.
        row["years_to_last_followup"] = round(days_to_last_exam / DAYS_PER_YEAR, 3)
        rows.append(row)
    return pd.DataFrame(rows), no_baseline


def add_split(labels, seed):
    """Assign every patient to the test set or to a cross-validation fold."""
    development, test = train_test_split(
        labels,
        test_size=TEST_FRACTION,
        stratify=labels["label_5y"],
        random_state=seed,
    )

    fold = {patient: "test" for patient in test["patient_id"]}
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    development = development.reset_index(drop=True)
    for number, (_, index) in enumerate(
        splitter.split(development, development["label_5y"])
    ):
        for patient in development.loc[index, "patient_id"]:
            fold[patient] = str(number)

    labels["fold"] = labels["patient_id"].map(fold)
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clinical", type=Path, required=True, help="Clinical table (Excel)"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="CSV file for the label table"
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed of the data split")
    args = parser.parse_args()

    exams, diagnosis_dates = read_clinical(args.clinical)
    labels, no_baseline = baseline_labels(exams, diagnosis_dates)
    labels = add_split(labels, args.seed)
    columns = [
        "patient_id",
        "exam_id",
        "label_2y",
        "label_5y",
        "years_to_cancer",
        "years_to_last_followup",
        "fold",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    labels[columns].to_csv(args.output, index=False)

    print(f"Wrote the baseline exams of {len(labels)} patients.")
    if no_baseline:
        print(
            f"Skipped {len(no_baseline)} patient(s) without an exam with "
            f"cancer_present = 0: {', '.join(no_baseline)}"
        )
    summary = labels.groupby("fold").agg(
        patients=("patient_id", "size"),
        positive_2y=("label_2y", "sum"),
        positive_5y=("label_5y", "sum"),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
