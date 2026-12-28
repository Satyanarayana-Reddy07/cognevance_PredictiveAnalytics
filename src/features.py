"""Feature engineering shared by training and serving."""
import pandas as pd

SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies"]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce")
    d["avg_monthly_spend"] = d["TotalCharges"] / d["tenure"].clip(lower=1)
    d["service_count"] = (d[SERVICES] == "Yes").sum(axis=1)
    d["is_new_customer"] = (d["tenure"] <= 12).astype(int)
    return d
