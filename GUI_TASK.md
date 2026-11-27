# GUI task: AMD Visual Acuity Predictor (React + FastAPI)

Owner: Waleed, on branch `gui-waleed`. Merged into `main` when finished.

## Goal

A web app where the user enters a patient's retinal (OCT) and demographic values
and gets the predicted Visual Acuity group (`grouped_VA`) with the probability of each class.

The ML model is being trained on `main` (step 3). Until it exists, the backend
must work with a **dummy model** so the GUI can be built and demoed in parallel.

## Folder layout (create only these; do NOT edit step1/step2/config/data files)

```
gui/
  backend/
    app.py               FastAPI server
    requirements.txt     fastapi, uvicorn, pandas, scikit-learn, joblib
    make_dummy_model.py  trains a quick placeholder model so the API works today
  frontend/              React app created with Vite (npm create vite@latest frontend -- --template react)
  README.md              how to run backend + frontend
```

## Model contract (must match exactly)

- File: `models/best_model.joblib` at the repo root. Load with `joblib.load`.
- It is a full scikit-learn `Pipeline` (preprocessing + classifier). It takes a
  **pandas DataFrame with raw values** in the columns below. Do NOT scale, log or
  encode anything in the backend: the pipeline does that itself.
- `model.predict(df)` returns labels such as `"ge70"`.
- `model.predict_proba(df)` returns probabilities in the order of `model.classes_`.

### Input columns (exact names, exact category spellings)

| Column | Type | Allowed values / range | Default shown in form (training median / most common) |
|---|---|---|---|
| Neurosensory | float >= 0 | voxels, typical 4,000,000 to 8,000,000 | 6248843.6 |
| RPE | float >= 0 | voxels, typical 300,000 to 750,000 | 543324.0 |
| IRF | float >= 0 | voxels, 0 to ~12,000,000 | 94.8 |
| SRF | float >= 0 | voxels, 0 to ~8,500,000 | 488.8 |
| SHRM | float >= 0 | voxels, 0 to ~5,000,000 | 2900.0 |
| Drusenoid_PED | float >= 0 | voxels, 0 to ~1,300,000 | 24730.8 |
| Serous_PED | float >= 0 | voxels, 0 to ~1,400,000 | 0.0 |
| Fibrovascular_PED | float >= 0 | voxels, 0 to ~14,000,000 | 56538.4 |
| DaysSinceBaseline | int | -1465 to 3416 (days since first injection; negative = before) | 465 |
| Eye | category | `Left`, `Right` | Left |
| IsFirstTreatedEye | category | `Yes`, `No` | Yes |
| Gender | category | `Female`, `Male` | Female |
| grouped_ethnicity | category | `White`, `Asian`, `Black`, `Other or unknown` | White |
| grouped_age | category | `50-59`, `60-69`, `70-79`, `ge80` | ge80 |

Output classes (ordered worst to best vision): `0-35`, `36-52`, `53-69`, `ge70` (ETDRS letters).

## Backend (FastAPI)

- `GET /health` returns `{"status": "ok", "model_loaded": true/false, "dummy": true/false}`.
- `GET /schema` returns the table above as JSON (columns, types, options, defaults), so the form can be built from it.
- `POST /predict` takes JSON with the 14 fields above. Validate it with Pydantic: categories must be one
  of the allowed values (use `Literal`), voxel values >= 0. Build a one-row DataFrame
  and return:
  ```json
  {"prediction": "53-69",
   "label": "53-69 letters (moderate vision)",
   "probabilities": {"0-35": 0.08, "36-52": 0.17, "53-69": 0.46, "ge70": 0.29},
   "dummy_model": false}
  ```
- Enable CORS for the Vite dev server (`http://localhost:5173`).
- Load `models/best_model.joblib` if it exists. Otherwise load `models/dummy_model.joblib`
  and set `dummy_model: true` in responses.

### Dummy model (`make_dummy_model.py`)

Reads `data/train.csv` and builds a Pipeline with the same input columns:
ColumnTransformer (log1p + StandardScaler on IRF, SRF, SHRM, Drusenoid_PED,
Serous_PED, Fibrovascular_PED; StandardScaler on Neurosensory, RPE, DaysSinceBaseline;
OneHotEncoder(handle_unknown="ignore") on Eye, IsFirstTreatedEye, Gender,
grouped_ethnicity; OrdinalEncoder with order 50-59, 60-69, 70-79, ge80 on grouped_age)
followed by LogisticRegression(max_iter=1000, class_weight="balanced").
Save it to `models/dummy_model.joblib`. It only exists so the GUI can be tested; the
real model comes from step 3.

## Frontend (React + Vite, plain CSS, no heavy UI library needed)

- Title: "AMD Visual Acuity Predictor" with a one-line explanation.
- Form in two sections:
  1. **Patient information:** dropdowns for Eye, IsFirstTreatedEye, Gender, Ethnicity, Age group;
     a number input for DaysSinceBaseline.
  2. **OCT retinal biomarkers (voxel counts):** 8 number inputs, each with a short tooltip
     (IRF = intraretinal fluid, SRF = subretinal fluid, SHRM = subretinal hyperreflective
     material, PED = pigment epithelium detachment, RPE = retinal pigment epithelium).
- Buttons: **Predict**, **Reset to defaults**, plus 2-3 **example patient** presets
  (e.g. a "healthy-looking scan" with low fluid and an "active disease" one with high SHRM/IRF/fvPED).
- Validation: no negative voxels and no empty fields. Show inline errors.
- Result card: the predicted VA group in large text and its meaning:
  - `0-35`: severe vision loss
  - `36-52`: moderate-severe
  - `53-69`: moderate
  - `ge70`: good vision, near driving standard
  
  Also show a horizontal probability bar for each of the 4 classes, in order, with %.
- If the backend returns `dummy_model: true`, show a small banner: "Using placeholder model".
- Show a friendly error if the backend is not running.
- Put the API URL in one constant (`http://localhost:8000`).

## How to run (put this in gui/README.md)

```
# terminal 1 (repo root)
pip install -r gui/backend/requirements.txt
python gui/backend/make_dummy_model.py
uvicorn gui.backend.app:app --reload --port 8000

# terminal 2
cd gui/frontend
npm install
npm run dev        # opens http://localhost:5173
```

## Done when

- [ ] The backend starts and `/predict` returns a prediction with the dummy model.
- [ ] The form submits, shows the predicted class and the probability bars.
- [ ] Bad input shows errors instead of crashing.
- [ ] Screenshots are saved to `gui/screenshots/` for the report.
- [ ] `models/*.joblib` and `gui/frontend/node_modules/` are NOT committed (check `.gitignore`).
