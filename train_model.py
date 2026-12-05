"""Train the report-selected Gradient Boosting deployment model and save artifacts."""
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

from diabetes_utils import RAW_FEATURES, TARGET, clean_raw_features, engineer_features

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "diabetes.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
DATA_URL = (
    "https://raw.githubusercontent.com/"
    "npradaschnor/Pima-Indians-Diabetes-Dataset/master/diabetes.csv"
)

def load_dataset():
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        print("Dataset not found. Downloading Pima Indians Diabetes CSV...")
        df = pd.read_csv(DATA_URL)
        DATA_PATH.parent.mkdir(exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
    required = RAW_FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df[required].drop_duplicates().reset_index(drop=True)

def main():
    df = load_dataset()
    X = clean_raw_features(df[RAW_FEATURES])
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Fit preprocessing on training data only.
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    X_train_eng = engineer_features(X_train_imp)
    X_test_eng = engineer_features(X_test_imp)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_eng)
    X_test_scaled = scaler.transform(X_test_eng)

    # The report identifies Gradient Boosting as its recommended deployment candidate.
    model = GradientBoostingClassifier(random_state=42)
    model.fit(X_train_scaled, y_train)

    probabilities = model.predict_proba(X_test_scaled)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }

    joblib.dump(model, MODEL_DIR / "diabetes_deployment_model.pkl")
    joblib.dump(imputer, MODEL_DIR / "diabetes_imputer.pkl")
    joblib.dump(scaler, MODEL_DIR / "diabetes_scaler.pkl")
    joblib.dump(metrics, MODEL_DIR / "evaluation_metrics.pkl")

    print("\nHeld-out test metrics")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print(f"\nArtifacts saved in {MODEL_DIR}")

if __name__ == "__main__":
    main()
