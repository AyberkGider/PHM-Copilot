import os
import pandas as pd
from xgboost import XGBRegressor

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "models", "rul_xgb_fd001.json")

    if not os.path.exists(model_path):
        print("Missing model:", model_path)
        print("Run: python src/train_rul_xgb.py")
        return

    feature_cols = ["setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]

    model = XGBRegressor()
    model.load_model(model_path)

    # importance by "gain" is usually more informative
    booster = model.get_booster()
    scores = booster.get_score(importance_type="gain")

    # Convert to a sorted table
    rows = []
    for f in feature_cols:
        rows.append((f, float(scores.get(f, 0.0))))
    imp = pd.DataFrame(rows, columns=["feature", "importance_gain"]).sort_values("importance_gain", ascending=False)

    out_dir = os.path.join(base_dir, "reports")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "rul_feature_importance_fd001.csv")
    imp.to_csv(out_path, index=False)

    print("Saved:", out_path)
    print("\nTop 10 features:")
    print(imp.head(10))

if __name__ == "__main__":
    main()