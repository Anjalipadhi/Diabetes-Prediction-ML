# Diabetes Prediction Using Machine Learning

An end-to-end academic project using the **Pima Indians Diabetes Database** (768 rows, 8 input features and the binary `Outcome` target). It includes a Jupyter notebook, a reproducible training script, saved model artifacts and a Streamlit prediction interface.

> **Medical disclaimer:** This project is for educational demonstration only. It is not a medical diagnosis and must not be used to make healthcare decisions.

## Project structure

```text
Diabetes-Prediction-ML/
├── app.py
├── train_model.py
├── diabetes_utils.py
├── Lab_Assignment_01_Corrected.ipynb
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── diabetes.csv
│   └── README.md
└── models/
    ├── diabetes_deployment_model.pkl
    ├── diabetes_imputer.pkl
    ├── diabetes_scaler.pkl
    └── evaluation_metrics.pkl
```

## Dataset

The project uses the Pima Indians Diabetes dataset. The CSV is stored at `data/diabetes.csv`. The dataset has 768 observations, eight predictors and the `Outcome` target column.

## Preprocessing and feature engineering

- Treat zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI as missing.
- Split into training and test sets (80/20, stratified, `random_state=42`).
- Fit median imputation on training data only.
- Create six engineered features: AgeGroup, BMICategory, GlucoseCategory, Glucose_BMI_Interaction, Log_Insulin and Log_DPF.
- Fit StandardScaler on training data only.
- Train a Gradient Boosting classifier for the Streamlit deployment. The notebook retains the MLP experiments and model comparisons.

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The training script saves four files in `models/`: the trained classifier, fitted imputer, fitted scaler and held-out evaluation metrics. If you change the dataset or training code, rerun `python train_model.py` and commit the newly generated model files.

## Deploy on Streamlit Community Cloud

1. Push the project files, including the four generated files in `models/`, to GitHub.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select this repository and the `main` branch.
4. Set the main file path to `app.py`, then deploy.
5. Streamlit installs dependencies from `requirements.txt`.

Do not commit private credentials or identifiable patient data.

## Evaluation from this training run

The model was evaluated on a stratified 20% held-out test split. The exact results from the generated `models/evaluation_metrics.pkl` are:

| Metric | Score |
|---|---:|
| Accuracy | 0.7208 |
| Precision | 0.6122 |
| Recall | 0.5556 |
| F1-score | 0.5825 |
| ROC-AUC | 0.8167 |

These scores describe this particular train/test split and are not a guarantee of performance on other populations or clinical use.
