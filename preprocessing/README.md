# Preprocessing

Utilities for preparing BIG-MRI DCE breast MRI data. Two versions are provided.

| Version | Script | Summary |
| --- | --- | --- |
| v1 | [`preprocess_images_v1.py`](preprocess_images_v1.py) | Resamples each T1 image independently to 1 mm isotropic spacing. |
| v2 | [`preprocess_images_v2.py`](preprocess_images_v2.py) | Standardizes each pre/post-contrast pair: LPS orientation, one shared 1 mm grid, fixed size. |

Both versions expect the same input layout:

```text
<input root>/
  BIGMRI*/              # one folder per patient
    YYYYMMDD/           # one folder per exam
      T1_pre.nii.gz
      T1_post_1.nii.gz
```

Install the dependencies from the repository root:

```bash
pip install -r requirements.txt
```

## v1

- Resamples `T1_pre.nii.gz` and every `T1_post*.nii.gz` to `(1.0, 1.0, 1.0)` mm spacing with linear interpolation.
- Keeps the origin and direction of each image. Orientation is not changed.
- Writes 32-bit float NIfTI and mirrors the input folder layout.
- Skips files that already exist in the output directory.

Set `INPUT_ROOT` and `OUTPUT_ROOT` at the top of the script, then run:

```bash
python preprocessing/preprocess_images_v1.py
```

## v2

For each exam, the pre-contrast image and the first post-contrast image are processed together:

1. Both images are reoriented to LPS.
2. Both images are resampled with B-spline interpolation onto one 1 mm isotropic grid defined by the pre-contrast image.
3. Both images are center-cropped or padded to 352 x 352 x 176 voxels.
4. Both images are saved as 16-bit signed integer NIfTI.

No registration and no intensity normalization are applied. Input files named `T1_W_pre.nii.gz` and `T1_W_post_1.nii.gz` are also accepted. The output is always named `T1_pre.nii.gz` and `T1_post_1.nii.gz` and mirrors the input folder layout. Exams that already exist in the output directory are skipped.

```bash
python preprocessing/preprocess_images_v2.py --input-root /path/to/BIG-MRI --output-root /path/to/output
```

## Label table

[`create_labels.py`](create_labels.py) creates the label table of the baseline from the clinical table. The clinical table has one row per lesion; the label table has one row per patient: her baseline exam.

```bash
python preprocessing/create_labels.py --clinical /path/to/clinical.xlsx --output /path/to/labels.csv
```

| Column | Content |
| --- | --- |
| `patient_id` | Patient identifier (`release_id` in the clinical table). |
| `exam_id` | Exam folder (`exam_folder` in the clinical table), for example `BIGMRI_0001/20200101`. |
| `label_2y` | 1 if breast cancer within 2 years after the baseline exam, otherwise 0. |
| `label_5y` | 1 if breast cancer within 5 years after the baseline exam, otherwise 0. |
| `years_to_cancer` | Time from the baseline exam to breast cancer in years. Empty if there is no recorded cancer. |
| `years_to_last_followup` | Time from the baseline exam to the last exam of the patient in years. Not used for the labels. |
| `fold` | `test` for the independent test set, or the cross-validation fold `0` to `3`. |

How the columns are defined:

- **Baseline exam.** The first exam of the patient with `cancer_present` = 0 (for an exam with several rows, the highest value). An exam with cancer present cannot be the baseline, so a patient whose first exam shows cancer gets her next cancer-free exam. Patients with a previous breast cancer are kept if they are cancer-free at the baseline. Patients without any exam with `cancer_present` = 0 have no baseline and are left out; the script lists them.
- **Time to cancer.** The time from the baseline date to the first recorded breast cancer after it: the earlier of a `Cancer Detection Date` after the baseline date and the date of a later exam with `cancer_present` = 1. A recurrence and a new primary cancer both count; they are not told apart. Diagnosis dates before the baseline (a previous cancer) are not used.
- **Labels.** `label_2y` is 1 if the time to cancer is at most 2 years, and `label_5y` is 1 if it is at most 5 years (1 year = 365.25 days; the boundary itself counts). All other patients are labeled 0. A patient without a recorded cancer after the baseline is negative at both horizons, whatever her follow-up: this is an assumption of the dataset.
- **Follow-up.** No follow-up is assumed after the last exam. `years_to_last_followup` is given for information only.
- **Data split.** 20% of the patients form the independent test set. The other patients are divided into 4 cross-validation folds. The split is made by patient, so all exams of a patient are in the same part, and every part has a similar share of patients with cancer. The split is fixed by `--seed` (default 0).
