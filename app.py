from pathlib import Path
import joblib
import numpy as np
import streamlit as st

from diabetes_utils import prepare_one_record

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="Diabetes Risk Prediction", page_icon="🩺", layout="centered")

@st.cache_resource
def load_artifacts():
    paths = [
        MODEL_DIR / "diabetes_deployment_model.pkl",
        MODEL_DIR / "diabetes_imputer.pkl",
        MODEL_DIR / "diabetes_scaler.pkl",
    ]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required model files are missing: " + ", ".join(missing) +
            ". Run `python train_model.py` and add the generated files to GitHub."
        )
    return joblib.load(paths[0]), joblib.load(paths[1]), joblib.load(paths[2])

st.title("🩺 Diabetes Risk Prediction")
st.write(
    "Enter the clinical measurements below to receive a machine-learning "
    "screening estimate based on the Pima Indians Diabetes dataset."
)
st.info(
    "Educational use only. This application is not a medical diagnosis "
    "and must not be used to make healthcare decisions."
)

try:
    model, imputer, scaler = load_artifacts()
except Exception as exc:
    st.error(str(exc))
    st.stop()

with st.form("patient_input_form"):
    st.subheader("Patient information")
    left, right = st.columns(2)
    with left:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
        glucose = st.number_input("Glucose (mg/dL)", min_value=0.0, max_value=300.0, value=120.0)
        blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=0.0, max_value=200.0, value=70.0)
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=100.0, value=20.0)
    with right:
        insulin = st.number_input("Insulin (mu U/ml)", min_value=0.0, max_value=1000.0, value=80.0)
        bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=30.0)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=30, step=1)
    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    if glucose <= 0 or bmi <= 0:
        st.error("Glucose and BMI must be greater than zero for a valid prediction.")
    else:
        raw_values = [
            pregnancies, glucose, blood_pressure, skin_thickness,
            insulin, bmi, dpf, age
        ]
        try:
            prepared = prepare_one_record(raw_values, imputer, scaler)
            probability = float(model.predict_proba(prepared)[0, 1])
            predicted_class = int(probability >= 0.5)

            st.divider()
            st.subheader("Prediction result")
            st.metric("Estimated diabetes probability", f"{probability * 100:.1f}%")
            st.progress(float(np.clip(probability, 0, 1)))
            if predicted_class == 1:
                st.warning("Model result: Higher likelihood of diabetes")
            else:
                st.success("Model result: Lower likelihood of diabetes")
            st.caption("Class label uses a 0.50 probability threshold.")
        except Exception as exc:
            st.error(f"Could not generate prediction: {exc}")

with st.expander("About this project"):
    st.write(
        "The deployment model is Gradient Boosting, the recommended candidate "
        "identified in the report's model-selection section. The model uses eight "
        "original inputs and six engineered features. Training-set median imputation "
        "and StandardScaler are reused for every prediction."
    )
