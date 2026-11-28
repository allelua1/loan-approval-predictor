"""Shared feature engineering and inference helpers.

Used by BOTH the training notebook and the web app, so exactly the same
transformations are applied at training time and at prediction time.
"""
import numpy as np
import pandas as pd

# Raw inputs an applicant provides (names match the Kaggle dataset columns).
RAW_INPUT_COLUMNS = [
    "Age", "Education", "Person Income", "Employee Experience",
    "Home Onwership", "Loan Amount", "Loan Intent", "Loan interest Rate",
    "Credit History", "Credit Score", "Previous Loan",
]

# Columns the model sees after feature engineering.
NUMERIC_FEATURES = [
    "Age", "Employee Experience", "Loan interest Rate", "Loan percentage",
    "Credit History", "Credit Score", "Interest_to_Credit_Score",
    "Experience_to_Age_Ratio", "Person Income_log", "Loan Amount_log",
    "Income_to_Loan_Ratio_log",
]
BINARY_FEATURES = ["Previous Loan"]
CATEGORICAL_FEATURES = ["Education", "Home Onwership", "Loan Intent"]
MODEL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def engineer(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw applicant columns into the model's input columns."""
    df = raw.copy()

    if not pd.api.types.is_numeric_dtype(df["Previous Loan"]):
        df["Previous Loan"] = df["Previous Loan"].map({"Yes": 1, "No": 0})
    if df["Previous Loan"].isna().any():
        raise ValueError("'Previous Loan' must be 'Yes' or 'No'.")

    income = df["Person Income"].astype(float).clip(lower=1)
    loan = df["Loan Amount"].astype(float).clip(lower=0)

    df["Loan percentage"] = (loan / income).round(2)
    df["Interest_to_Credit_Score"] = df["Loan interest Rate"] / (df["Credit Score"] + 1)
    df["Experience_to_Age_Ratio"] = df["Employee Experience"] / (df["Age"] + 1)
    df["Person Income_log"] = np.log1p(income)
    df["Loan Amount_log"] = np.log1p(loan)
    df["Income_to_Loan_Ratio_log"] = np.log1p(income / (loan + 1))

    return df[MODEL_FEATURES]


def predict_applicant(pipeline, threshold: float, applicant: dict) -> dict:
    """Predict for ONE applicant given as a dict of raw inputs.

    The model's positive class is 'approved', so the probability returned is
    the estimated probability that the loan is approved.
    """
    raw = pd.DataFrame([applicant])[RAW_INPUT_COLUMNS]
    proba = float(pipeline.predict_proba(engineer(raw))[0, 1])
    return {"approval_probability": proba, "approved": proba >= threshold}


def contributions(pipeline, X: pd.DataFrame):
    """Per-feature contributions (SHAP values, log-odds units) for an XGBoost pipeline.

    Uses XGBoost's built-in TreeSHAP, so no extra dependency is needed.
    Returns (transformed_X, contribution_matrix, base_values).
    """
    import xgboost as xgb

    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    Xt = prep.transform(X)
    dmatrix = xgb.DMatrix(Xt.values, feature_names=list(Xt.columns))
    contribs = model.get_booster().predict(
        dmatrix, pred_contribs=True, validate_features=False
    )
    return Xt, contribs[:, :-1], contribs[:, -1]


def explain_applicant(pipeline, applicant: dict) -> pd.Series:
    """Feature contributions for ONE applicant, with human-readable labels.

    Positive values push towards APPROVAL, negative values towards REJECTION.
    One-hot columns of the same category (e.g. all Education_* columns) are
    summed into a single entry. Returned sorted from most negative to most positive.
    """
    raw = pd.DataFrame([applicant])[RAW_INPUT_COLUMNS]
    Xt, values, _ = contributions(pipeline, engineer(raw))

    grouped = {}
    for col, value in zip(Xt.columns, values[0]):
        key = next((p[0] for p in _PREFIXES if col.startswith(p[0])), None) or col
        grouped[key] = grouped.get(key, 0.0) + float(value)

    labelled = {describe_feature(k, applicant): v for k, v in grouped.items()}
    return pd.Series(labelled).sort_values()


_FRIENDLY = {
    "Person Income_log": "Annual income",
    "Loan Amount_log": "Loan amount",
    "Income_to_Loan_Ratio_log": "Income relative to loan size",
    "Interest_to_Credit_Score": "Interest rate relative to credit score",
    "Experience_to_Age_Ratio": "Work experience relative to age",
    "Loan percentage": "Loan as a share of income",
    "Loan interest Rate": "Interest rate",
    "Previous Loan": "Previous loan default on file",
    "Employee Experience": "Work experience",
}
# (one-hot column prefix, label, raw applicant column)
_PREFIXES = (
    ("Education_", "Education", "Education"),
    ("Home Onwership_", "Home ownership", "Home Onwership"),
    ("Loan Intent_", "Loan purpose", "Loan Intent"),
)


def friendly_name(column: str) -> str:
    """Human-readable label for a model feature."""
    if column in _FRIENDLY:
        return _FRIENDLY[column]
    for prefix, label, _ in _PREFIXES:
        if column.startswith(prefix):
            return f"{label}: {column[len(prefix):]}"
    return column


def describe_feature(key: str, applicant: dict) -> str:
    """Readable label for an explanation entry, including the applicant's own value."""
    for prefix, label, raw_col in _PREFIXES:
        if key == prefix:
            return f"{label}: {applicant[raw_col]}"
    a = applicant
    special = {
        "Previous Loan": ("Previous loan default on file" if a["Previous Loan"] == "Yes"
                          else "No previous loan default on file"),
        "Credit Score": f"Credit score ({a['Credit Score']})",
        "Credit History": f"Credit history ({a['Credit History']} years)",
        "Person Income_log": f"Annual income (${a['Person Income']:,.0f})",
        "Loan Amount_log": f"Loan amount (${a['Loan Amount']:,.0f})",
        "Loan interest Rate": f"Interest rate ({a['Loan interest Rate']:.2f}%)",
        "Age": f"Age ({a['Age']})",
        "Employee Experience": f"Work experience ({a['Employee Experience']} years)",
        "Loan percentage": (f"Loan as a share of income "
                            f"({a['Loan Amount'] / max(a['Person Income'], 1):.0%})"),
    }
    return special.get(key, friendly_name(key))
