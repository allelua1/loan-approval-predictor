"""Loan Approval Predictor - Streamlit app.

Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import streamlit as st

from features import explain_applicant, predict_applicant

BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    pipeline = joblib.load(BASE_DIR / "loan_model.joblib")
    meta = json.loads((BASE_DIR / "model_meta.json").read_text())
    return pipeline, meta


try:
    pipeline, meta = load_artifacts()
except FileNotFoundError as err:
    st.error(f"Model files not found ({err.filename}). Make sure `loan_model.joblib` and "
             "`model_meta.json` are in the same folder as `app.py`.")
    st.stop()

ranges, cats, threshold = meta["ranges"], meta["categories"], meta["threshold"]


def default(col: str) -> float:
    return ranges[col]["median"]


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("About")
    st.write(
        "This demo estimates whether a loan application is likely to be **approved**, "
        "using an XGBoost model trained on a public (synthetic) Kaggle loan dataset."
    )
    st.subheader("Model quality (held-out test set)")
    m = meta["test_metrics"]
    st.metric("F1-score", f"{m['F1']:.3f}")
    st.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}")
    st.caption(f"Precision {m['Precision']:.2f} · Recall {m['Recall']:.2f} · "
               f"Decision threshold {threshold:.2f}")
    st.warning("Educational project. Not a real credit decision.")

# --------------------------------------------------------------------- form
st.title("🏦 Loan Approval Predictor")
st.write("Enter the applicant's details and click **Predict**.")

with st.form("applicant_form"):
    st.subheader("Applicant")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", min_value=18, max_value=100, value=int(default("Age")), step=1)
    education = c2.selectbox("Education", cats["Education"])
    experience = c1.number_input("Work experience (years)", min_value=0, max_value=60,
                                 value=int(default("Employee Experience")), step=1)
    home = c2.selectbox("Home ownership", cats["Home Onwership"])
    income = c1.number_input("Annual income ($)", min_value=1_000, max_value=10_000_000,
                             value=int(default("Person Income")), step=1_000)

    st.subheader("Credit profile")
    c3, c4 = st.columns(2)
    credit_score = c3.number_input("Credit score", min_value=300, max_value=850,
                                   value=int(default("Credit Score")), step=1)
    credit_history = c4.number_input("Credit history length (years)", min_value=0, max_value=60,
                                     value=int(default("Credit History")), step=1)
    previous_loan = c3.radio("Previous loan default on file?", ["No", "Yes"], horizontal=True,
                             help="In the source dataset this flag is 'previous loan defaults on file'.")

    st.subheader("Loan request")
    c5, c6 = st.columns(2)
    loan_amount = c5.number_input("Loan amount ($)", min_value=500, max_value=1_000_000,
                                  value=int(default("Loan Amount")), step=500)
    loan_intent = c6.selectbox("Loan purpose", cats["Loan Intent"])
    interest = c5.number_input("Interest rate (%)", min_value=0.0, max_value=40.0,
                               value=round(default("Loan interest Rate"), 2), step=0.1, format="%.2f")

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

# ------------------------------------------------------------------- result
if submitted:
    applicant = {
        "Age": age, "Education": education, "Person Income": income,
        "Employee Experience": experience, "Home Onwership": home,
        "Loan Amount": loan_amount, "Loan Intent": loan_intent,
        "Loan interest Rate": interest, "Credit History": credit_history,
        "Credit Score": credit_score, "Previous Loan": previous_loan,
    }

    # Input sanity checks
    if experience >= age:
        st.error("Work experience cannot be greater than or equal to age.")
        st.stop()
    if credit_history > age - 15:
        st.warning("Credit history looks long for this age; double-check the value.")

    outside = [
        f"**{col}** = {applicant[col]:,.2f} (training range {r['min']:,.0f} to {r['max']:,.0f})"
        for col, r in ranges.items() if not r["min"] <= applicant[col] <= r["max"]
    ]
    if outside:
        st.warning("Some inputs are outside the range the model was trained on, so the "
                   "prediction may be less reliable:\n\n- " + "\n- ".join(outside))

    result = predict_applicant(pipeline, threshold, applicant)
    prob = result["approval_probability"]

    st.divider()
    if result["approved"]:
        st.success("### ✅ Likely APPROVED")
    else:
        st.error("### ❌ Likely REJECTED")

    st.metric("Estimated approval probability", f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption(f"The application is classed as approved when the probability is at least {threshold:.0%}.")

    # "Why this result?" - XGBoost TreeSHAP contributions
    try:
        contrib = explain_applicant(pipeline, applicant)
        helps = contrib[contrib > 0].sort_values(ascending=False).head(4)
        hurts = contrib[contrib < 0].sort_values().head(4)
        with st.expander("Why this result?", expanded=True):
            left, right = st.columns(2)
            left.markdown("**Pushing towards approval** ✅")
            for name in helps.index:
                left.write(f"- {name}")
            if helps.empty:
                left.write("_none_")
            right.markdown("**Pushing towards rejection** ⚠️")
            for name in hurts.index:
                right.write(f"- {name}")
            if hurts.empty:
                right.write("_none_")
            st.caption("Based on SHAP values from the model; features are ranked by the size of "
                       "their influence on this specific prediction.")
    except Exception:  # explanation is a bonus; never break the prediction
        pass
