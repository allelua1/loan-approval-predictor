# 🏦 Loan Approval Predictor

A machine-learning web app that estimates whether a loan application is likely to be **approved**, and explains which factors drove the result.

**Live demo:** `(https://loan-approval-predictor-gq5fyt6p2s7igjawm7sbat.streamlit.app/#loan-request)`

## What it does

* Takes applicant details (age, education, income, credit score, loan request, etc.).
* Returns the estimated **approval probability** and an Approved / Rejected decision.
* Shows a **"Why this result?"** panel (SHAP values) listing the factors pushing towards approval or rejection.
* Warns when inputs fall outside the range the model was trained on.

> ⚠️ Educational project built on a public, apparently synthetic dataset. It is **not** a real credit decision tool.

## Project structure

```
├── app.py                              # Streamlit web app
├── features.py                         # Feature engineering shared by notebook and app
├── loan_model.joblib                   # Trained pipeline (scaling + encoding + XGBoost)
├── model_meta.json                     # Threshold, category values, input ranges, test metrics
├── requirements.txt
├── Loan_Approval_Prediction_Fixed.ipynb  # Full training notebook (run in Google Colab)
└── README.md
```

## Data

[Loan Approval Dataset](https://www.kaggle.com/datasets/muhammadmusharraf444/loan-approval-dataset) (Kaggle, CC0): 45,000 applications with 13 input columns and a binary outcome. About 22% of applications are in the minority outcome class.

## Approach

1. **Cleaning:** removed duplicates and impossible values (age > 100, experience > 60).
2. **Target check:** the direction of `Loan Status` is verified from the data (prior defaults should be approved far less often) rather than assumed.
3. **Fairness:** approval rates compared across gender, education, home ownership and age band. `Gender` is **excluded** from the model.
4. **Feature engineering:** loan-to-income share, income-to-loan ratio, interest-to-credit-score ratio, experience-to-age ratio, log transforms of income and loan amount.
5. **No leakage:** the data is split first; scaling and encoding live inside a scikit-learn `Pipeline`; outlier bounds come from the training set only; the test set is used once at the end.
6. **Models compared with 5-fold CV:** Logistic Regression, Random Forest, XGBoost, then **tuned XGBoost** with `RandomizedSearchCV`.
7. **Decision threshold** chosen on out-of-fold training predictions (the data is imbalanced, so 0.5 is not automatically best).
8. **Explainability:** SHAP global importance and local explanations, including the model's confident mistakes.

## Results (held-out test set)

<!-- Paste the table printed by Section 11.2 of the notebook here -->

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| _paste from notebook_ | | | | | | |

## Run locally

```bash
git clone <your-repo-url>
cd <your-repo>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model

1. Open the notebook in Google Colab and add `KAGGLE_USERNAME` and `KAGGLE_KEY` to **Secrets** (or upload the CSV when asked).
2. **Runtime → Run all.**
3. Section 11 downloads `loan_artifacts.zip` containing `loan_model.joblib`, `model_meta.json`, `features.py` and a `requirements.txt` pinned to the training versions. Copy them into this repo, replacing the old files.

## Deploy

**Streamlit Community Cloud (free)**
1. Push the repo to GitHub (the model file is only about 1 MB, so no Git LFS is needed).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select the repo, branch `main`, main file `app.py`.
3. Under *Advanced settings* choose Python 3.11 or 3.12, then **Deploy**.

**Hugging Face Spaces (alternative):** create a Space with the *Streamlit* SDK and upload the same files.

## Limitations

* The dataset appears to be synthetic; real lending data is messier and relationships will differ.
* `Loan interest Rate` is usually set *after* risk assessment, so real applicants would not know it in advance. A production system would remove it or replace it with a pre-underwriting estimate.
* `Age` is used as a risk factor and would need legal and fairness review in a real deployment.
* Probabilities are model scores, not guaranteed likelihoods.
* The model only knows the value ranges it was trained on (see `model_meta.json`).

## Tech stack

Python · pandas · scikit-learn · XGBoost · SHAP · Streamlit
