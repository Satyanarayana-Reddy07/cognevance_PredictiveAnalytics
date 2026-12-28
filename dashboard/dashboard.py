from pathlib import Path
import pandas as pd, streamlit as st

R = Path(__file__).resolve().parents[1] / "reports"
preds = pd.read_csv(R / "test_predictions.csv")
st.title("Churn Analytics Dashboard")
contract = st.multiselect("Contract", sorted(preds.Contract.unique()), sorted(preds.Contract.unique()))
d = preds[preds.Contract.isin(contract)]
if d.empty:
    st.info("Select at least one contract type.")
    st.stop()
a, b, c = st.columns(3)
a.metric("Customers (test set)", len(d))
b.metric("Actual churn", f"{d.actual.mean():.1%}")
c.metric("High risk (≥60%)", int((d.churn_probability >= 0.6).sum()))
st.subheader("Actual churn rate by contract")
st.bar_chart(d.groupby("Contract").actual.mean())
st.subheader("Highest-risk customers")
st.dataframe(d.nlargest(20, "churn_probability")[["tenure", "Contract", "MonthlyCharges", "churn_probability"]])
st.subheader("Model comparison")
st.dataframe(pd.read_csv(R / "model_comparison.csv"))
for n in ["roc_curves", "confusion_matrix", "feature_importance"]:
    st.image(str(R / f"{n}.png"))
