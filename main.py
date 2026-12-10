from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

model = joblib.load('best_model.pkl')
# scaler = joblib.load('scaler.pkl')   # only if model is a bare estimator that needs it

FEATURE_COLUMNS = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]

app = FastAPI()

class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    ph: float
    sulphates: float
    alcohol: float

@app.get("/")
def home():
    return {'message': "Welcome to wine quality FastAPI model."}

@app.post("/predict")
def predict(wine: WineFeatures):
    features = pd.DataFrame([{
        "fixed acidity":        wine.fixed_acidity,
        "volatile acidity":     wine.volatile_acidity,
        "citric acid":          wine.citric_acid,
        "residual sugar":       wine.residual_sugar,
        "chlorides":            wine.chlorides,
        "free sulfur dioxide":  wine.free_sulfur_dioxide,
        "total sulfur dioxide": wine.total_sulfur_dioxide,
        "density":              wine.density,
        "pH":                   wine.ph,
        "sulphates":            wine.sulphates,
        "alcohol":              wine.alcohol,
    }], columns=FEATURE_COLUMNS)

    prediction = model.predict(features)
    return {"predicted quality": str(prediction[0])}