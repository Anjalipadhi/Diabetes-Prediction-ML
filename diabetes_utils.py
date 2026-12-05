
"""Shared preprocessing helpers for the Pima Indians Diabetes project."""
import numpy as np
import pandas as pd

RAW_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
TARGET = "Outcome"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
ENGINEERED_FEATURES = RAW_FEATURES + [
    "AgeGroup", "BMICategory", "GlucoseCategory",
    "Glucose_BMI_Interaction", "Log_Insulin", "Log_DPF"
]

def clean_raw_features(X: pd.DataFrame) -> pd.DataFrame:
    """Validate column order and convert medically implausible zero values to NaN."""
    X = X.copy()
    X = X[RAW_FEATURES]
    X[ZERO_AS_MISSING] = X[ZERO_AS_MISSING].replace(0, np.nan)
    return X

def engineer_features(X_imputed) -> pd.DataFrame:
    """Create the six engineered features described in the project report."""
    X = pd.DataFrame(X_imputed, columns=RAW_FEATURES).copy()

    X["AgeGroup"] = np.select(
        [
            X["Age"] <= 30,
            (X["Age"] > 30) & (X["Age"] <= 45),
            (X["Age"] > 45) & (X["Age"] <= 60),
            X["Age"] > 60,
        ],
        [0, 1, 2, 3],
        default=0,
    )
    X["BMICategory"] = np.select(
        [
            X["BMI"] < 18.5,
            (X["BMI"] >= 18.5) & (X["BMI"] < 25),
            (X["BMI"] >= 25) & (X["BMI"] < 30),
            X["BMI"] >= 30,
        ],
        [0, 1, 2, 3],
        default=1,
    )
    X["GlucoseCategory"] = np.select(
        [
            X["Glucose"] <= 140,
            (X["Glucose"] > 140) & (X["Glucose"] < 200),
            X["Glucose"] >= 200,
        ],
        [0, 1, 2],
        default=0,
    )
    X["Glucose_BMI_Interaction"] = X["Glucose"] * X["BMI"]
    X["Log_Insulin"] = np.log1p(X["Insulin"].clip(lower=0))
    X["Log_DPF"] = np.log1p(X["DiabetesPedigreeFunction"].clip(lower=0))
    return X[ENGINEERED_FEATURES]

def prepare_one_record(raw_values, imputer, scaler):
    """Apply the saved training-time transformations to one patient's input."""
    frame = pd.DataFrame([raw_values], columns=RAW_FEATURES)
    frame = clean_raw_features(frame)
    imputed = imputer.transform(frame)
    engineered = engineer_features(imputed)
    return scaler.transform(engineered)
