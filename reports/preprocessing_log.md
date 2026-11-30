# Preprocessing log

Raw file: `AMD_longitudinal_MEH_v4.csv`, 169,716 rows x 16 columns

## Missing values in the raw data

| Column | Missing | % |
|---|---|---|
| ID | 0 | 0.0% |
| DaysSinceBaseline | 0 | 0.0% |
| Eye | 0 | 0.0% |
| FirstTreatedEye | 15 | 0.0% |
| Gender | 15 | 0.0% |
| Neurosensory | 32,337 | 19.1% |
| RPE | 32,337 | 19.1% |
| IRF | 32,337 | 19.1% |
| SRF | 32,337 | 19.1% |
| SHRM | 32,337 | 19.1% |
| Drusenoid_PED | 32,337 | 19.1% |
| Serous_PED | 32,337 | 19.1% |
| Fibrovascular_PED | 32,337 | 19.1% |
| grouped_ethnicity | 0 | 0.0% |
| grouped_age | 16 | 0.0% |
| grouped_VA | 27,975 | 16.5% |

## Cleaning steps

| Step | Rows left | Patients (IDs) left |
|---|---|---|
| 0. Raw data | 169,716 | 3,359 |
| 1. Drop rows without grouped_VA (no label to learn from) | 141,741 | 3,358 |
| 2. Drop rows without OCT measurements (no scan that visit) | 115,332 | 3,212 |
| 3. Drop rows with missing gender / first-treated eye / age | 115,332 | 3,212 |
| 4. Drop exact duplicate rows | 115,332 | 3,212 |
| 5. Drop failed segmentations (Neurosensory < 1,000,000 or RPE < 100,000 voxels; a normal retina is ~6M) | 115,036 | 3,212 |

Feature engineering: `FirstTreatedEye` replaced by `IsFirstTreatedEye` (Yes if this row's eye is the first treated eye). `ID` is kept only for grouping; it is NOT used as a model feature.

Sanity check: negative voxel counts = 0

## Train/test split (grouped by patient ID)

A random row-wise split would put visits of the same patient in both sets, letting the model memorise individual patients. `ID` identifies a patient (both eyes share it), so we use `GroupShuffleSplit(test_size=0.2, random_state=42)` with `groups=ID`.

| Set | Rows | Patients | % of rows |
|---|---|---|---|
| Train | 92,369 | 2,569 | 80.3% |
| Test | 22,667 | 643 | 19.7% |

Patients shared between train and test: **0** (leakage check passed)

### Class distribution

| grouped_VA | Train rows | Train % | Test rows | Test % |
|---|---|---|---|---|
| 0-35 | 13,699 | 14.8% | 3,832 | 16.9% |
| 36-52 | 10,816 | 11.7% | 2,549 | 11.2% |
| 53-69 | 23,638 | 25.6% | 6,240 | 27.5% |
| ge70 | 44,216 | 47.9% | 10,046 | 44.3% |

Saved: `data/train.csv`, `data/test.csv`, `data/clean_full.csv`