from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


FEATURE_COLUMNS = [
    "Neurosensory",
    "RPE",
    "IRF",
    "SRF",
    "SHRM",
    "Drusenoid_PED",
    "Serous_PED",
    "Fibrovascular_PED",
    "DaysSinceBaseline",
    "Eye",
    "IsFirstTreatedEye",
    "Gender",
    "grouped_ethnicity",
    "grouped_age",
]

CLASSES = ["0-35", "36-52", "53-69", "ge70"]
CLASS_LABELS = {
    "0-35": "0-35 letters (severe vision loss)",
    "36-52": "36-52 letters (moderate-severe vision)",
    "53-69": "53-69 letters (moderate vision)",
    "ge70": "ge70 letters (good vision, near driving standard)",
}

SCHEMA_COLUMNS = [
    {"name": "Neurosensory", "type": "float", "minimum": 0, "default": 6248843.6},
    {"name": "RPE", "type": "float", "minimum": 0, "default": 543324.0},
    {"name": "IRF", "type": "float", "minimum": 0, "default": 94.8, "description": "Intraretinal fluid"},
    {"name": "SRF", "type": "float", "minimum": 0, "default": 488.8, "description": "Subretinal fluid"},
    {
        "name": "SHRM",
        "type": "float",
        "minimum": 0,
        "default": 2900.0,
        "description": "Subretinal hyperreflective material",
    },
    {
        "name": "Drusenoid_PED",
        "type": "float",
        "minimum": 0,
        "default": 24730.8,
        "description": "Drusenoid pigment epithelium detachment (PED)",
    },
    {
        "name": "Serous_PED",
        "type": "float",
        "minimum": 0,
        "default": 0.0,
        "description": "Serous pigment epithelium detachment (PED)",
    },
    {
        "name": "Fibrovascular_PED",
        "type": "float",
        "minimum": 0,
        "default": 56538.4,
        "description": "Fibrovascular pigment epithelium detachment (PED)",
    },
    {
        "name": "DaysSinceBaseline",
        "type": "int",
        "minimum": -1465,
        "maximum": 3416,
        "default": 465,
        "description": "Days since first injection; negative values are before it",
    },
    {"name": "Eye", "type": "category", "options": ["Left", "Right"], "default": "Left"},
    {
        "name": "IsFirstTreatedEye",
        "type": "category",
        "options": ["Yes", "No"],
        "default": "Yes",
    },
    {"name": "Gender", "type": "category", "options": ["Female", "Male"], "default": "Female"},
    {
        "name": "grouped_ethnicity",
        "type": "category",
        "options": ["White", "Asian", "Black", "Other or unknown"],
        "default": "White",
    },
    {
        "name": "grouped_age",
        "type": "category",
        "options": ["50-59", "60-69", "70-79", "ge80"],
        "default": "ge80",
    },
]

REPO_ROOT = Path(__file__).resolve().parents[2]
BEST_MODEL_PATH = REPO_ROOT / "models" / "best_model.joblib"
ROOT_DUMMY_MODEL_PATH = REPO_ROOT / "models" / "dummy_model.joblib"
GUI_DUMMY_MODEL_PATH = Path(__file__).resolve().parent / "models" / "dummy_model.joblib"

model = None
dummy_model = False
if BEST_MODEL_PATH.exists():
    model = joblib.load(BEST_MODEL_PATH)
elif ROOT_DUMMY_MODEL_PATH.exists():
    model = joblib.load(ROOT_DUMMY_MODEL_PATH)
    dummy_model = True
elif GUI_DUMMY_MODEL_PATH.exists():
    model = joblib.load(GUI_DUMMY_MODEL_PATH)
    dummy_model = True

app = FastAPI(title="AMD Visual Acuity Predictor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionInput(BaseModel):
    Neurosensory: float = Field(ge=0)
    RPE: float = Field(ge=0)
    IRF: float = Field(ge=0)
    SRF: float = Field(ge=0)
    SHRM: float = Field(ge=0)
    Drusenoid_PED: float = Field(ge=0)
    Serous_PED: float = Field(ge=0)
    Fibrovascular_PED: float = Field(ge=0)
    DaysSinceBaseline: int = Field(ge=-1465, le=3416)
    Eye: Literal["Left", "Right"]
    IsFirstTreatedEye: Literal["Yes", "No"]
    Gender: Literal["Female", "Male"]
    grouped_ethnicity: Literal["White", "Asian", "Black", "Other or unknown"]
    grouped_age: Literal["50-59", "60-69", "70-79", "ge80"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "dummy": dummy_model}


@app.get("/schema")
def schema():
    return {"columns": SCHEMA_COLUMNS}


@app.post("/predict")
def predict(patient: PredictionInput):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="No model is available. Run gui/backend/make_dummy_model.py first.",
        )

    frame = pd.DataFrame(
        [{column: getattr(patient, column) for column in FEATURE_COLUMNS}],
        columns=FEATURE_COLUMNS,
    )
    prediction = str(model.predict(frame)[0])
    model_classes = [str(label) for label in model.classes_]
    model_probabilities = model.predict_proba(frame)[0]
    probabilities = {
        label: float(model_probabilities[model_classes.index(label)])
        if label in model_classes
        else 0.0
        for label in CLASSES
    }

    if prediction not in CLASS_LABELS:
        raise HTTPException(status_code=500, detail="The model returned an unknown visual acuity class.")

    return {
        "prediction": prediction,
        "label": CLASS_LABELS[prediction],
        "probabilities": probabilities,
        "dummy_model": dummy_model,
    }
