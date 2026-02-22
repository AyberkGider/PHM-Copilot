import os
import pandas as pd
from xgboost import XGBRegressor

def find_project_root(start_path: str) -> str:
    """
    Walk upwards until we find the PHM-Copilot project root
    (identified by having folders: models/ and data/).
    """
    cur = os.path.abspath(start_path)
    while True:
        has_models = os.path.isdir(os.path.join(cur, "models"))
        has_data = os.path.isdir(os.path.join(cur, "data"))
        has_app = os.path.isdir(os.path.join(cur, "app"))
        if has_models and has_data and has_app:
            return cur

        parent = os.path.dirname(cur)
        if parent == cur:
            raise FileNotFoundError("Project root not found. Make sure you run inside PHM-Copilot.")
        cur = parent

def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = find_project_root(script_dir)

    model_path = os.path.join(project_root, "models", "rul_xgb_fd001_fe.json")
    data_path = os.path.join(project_root, "data", "processed", "train_FD001_features.csv")

    if not os.path.exists(model_path):
        print("Missing model:", model_path)
        print("Fix: python src/train_rul_xgb_fe.py  (this creates rul_xgb_fd001_fe.json)")
        return

    if not os.path.exists(data_path):
        print("Missing data:", data_path)
        print("Fix: python src/make_features_fd001.py")
        return

    df = pd.read_csv(data_path)
    drop_cols = {"unit_id", "cycle", "RUL"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    model = XGBRegressor()
    model.load_model(model_path)

    booster = model.get_booster()
    scores = booster.get_score(importance_type="gain")

    rows = [(f, float(scores.get(f, 0.0))) for f in feature_cols]
    imp = pd.DataFrame(rows, columns=["feature", "importance_gain"]).sort_values(
        "importance_gain", ascending=False
    )

    out_dir = os.path.join(project_root, "reports")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "rul_feature_importance_fd001_fe.csv")
    imp.to_csv(out_path, index=False)

    print("Saved:", out_path)
    print("\nTop 10 features:")
    print(imp.head(10))

if __name__ == "__main__":
    main()