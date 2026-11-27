# AMD Visual Acuity Predictor

This project contains a FastAPI API and a React/Vite form for estimating a visual acuity group from raw patient and OCT values.

## Run the backend

From the repository root:

```powershell
python -m pip install -r gui\backend\requirements.txt
python gui\backend\make_dummy_model.py
python -m uvicorn gui.backend.app:app --reload --port 8000
```

The API uses `models/best_model.joblib` from the repository root when it is available. Otherwise, it uses the placeholder pipeline generated at `gui/backend/models/dummy_model.joblib`. The dummy artifact stays under `gui/` to keep generated files within this task's workspace boundary; it is ignored by Git. Once the real model is present at the root model path, the API loads it without code changes.

Useful endpoints:

- `GET http://localhost:8000/health`
- `GET http://localhost:8000/schema`
- `POST http://localhost:8000/predict`

## Run the frontend

In another terminal:

```powershell
cd gui\frontend
npm.cmd install
npm.cmd run dev
```

Open the Vite URL shown in the terminal (normally `http://localhost:5173`). The frontend submits the raw form values; preprocessing is performed only by the scikit-learn pipeline.

## Model files

Do not commit generated `*.joblib` models or `gui/frontend/node_modules/`. The app currently uses a placeholder model for demonstration only; predictions are not clinical advice.
