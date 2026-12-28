import json
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Table, TableStyle

R = Path(__file__).resolve().parents[1] / "reports"
s = getSampleStyleSheet()
info = json.load(open(R / "summary.json"))
res = pd.read_csv(R / "model_comparison.csv")
best = res.iloc[0]
H = lambda t: Paragraph(t, s["Heading2"])
P = lambda t: Paragraph(t, s["BodyText"])
tbl = Table([list(res.columns)] + res.astype(str).values.tolist())
tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
story = [Paragraph("Customer Churn Prediction - Project Report", s["Title"]),
    H("1. Problem"), P("Predict which telecom customers are likely to leave, so retention teams can act early."),
    H("2. Data"), P(f"IBM Telco Customer Churn sample: {info['rows']} customers, churn rate {info['churn_rate']:.1%}."),
    H("3. Pipeline"), P("Numeric conversion, median imputation, scaling, one-hot encoding. Engineered features: average monthly spend, service count, new-customer flag. 80/20 stratified split."),
    H("4. Models"), P("Four models, including a neural network, compared with 5-fold cross-validation."), tbl,
    P(f"<b>{info['best_model']}</b> was chosen by CV AUC ({best.cv_auc:.3f}). Test AUC {best.test_auc:.3f}, accuracy {best.accuracy:.1%}, recall {best.recall:.1%}. The top models are very close."),
    H("5. Results")]
for n in ["roc_curves", "confusion_matrix", "feature_importance"]:
    story.append(Image(str(R / f"{n}.png"), width=330, height=247, kind="proportional"))
story += [H("6. Deployment"), P("FastAPI serves /predict and a web form; Streamlit shows the dashboard; a Dockerfile is included for cloud hosting."),
    H("7. Limitations and next steps"), P(f"At the 0.5 threshold the model finds only {best.recall:.0%} of churners; a lower threshold would catch more at the cost of false alarms. It is a sample dataset, so validate on real company data before use.")]
SimpleDocTemplate(str(R / "Project_Report.pdf")).build(story)
