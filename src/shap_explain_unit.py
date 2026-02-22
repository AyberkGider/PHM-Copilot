import os
import pandas as pd
import numpy as np
import shap
from xgboost import XGBRegressor

def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    model_path = os.path.join(base_dir, "models", "rul_xgb_fd001.json")
    data_path  = os.path.join(base_dir, "data", "processed", "train_FD001_labeled.csv")

    if not os.path.exists(model_path):
        print("Missing model:", model_path)
        print("Run: python src/train_rul_xgb.py")
        return
    if not os.path.exists(data_path):
        print("Missing data:", data_path)
        print("Run: python src/make_rul_labels.py")
        return

    df = pd.read_csv(data_path)

    feature_cols = ["setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]
    model = XGBRegressor()
    model.load_model(model_path)

    # Choose one unit and explain its last cycle row
    unit_id = int(df["unit_id"].iloc[0])
    unit_df = df[df["unit_id"] == unit_id].sort_values("cycle")
    x_row = unit_df[feature_cols].iloc[[-1]]  # keep as DataFrame

    # Use a small background sample for speed
    background = df[feature_cols].sample(n=min(2000, len(df)), random_state=42)

    explainer = shap.Explainer(model, background)
    shap_values = explainer(x_row)

    # Build a simple table: feature contribution
    contrib = pd.DataFrame({
        "feature": feature_cols,
        "shap_value": shap_values.values[0]
    }).sort_values("shap_value", ascending=False)

    out_dir = os.path.join(base_dir, "reports")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"shap_unit_{unit_id}_lastrow.csv")
    contrib.to_csv(out_path, index=False)

    pred = float(model.predict(x_row)[0])
    true_rul = float(unit_df["RUL"].iloc[-1])

    print("Unit:", unit_id)
    print("Predicted RUL:", round(pred, 3))
    print("True RUL (last row):", round(true_rul, 3))
    print("Saved SHAP table:", out_path)
    print("\nTop 10 positive contributions:")
    print(contrib.head(10))

if __name__ == "__main__":
    main()