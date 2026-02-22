import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    in_path = os.path.join(base_dir, "data", "processed", "train_FD001_features.csv")

    if not os.path.exists(in_path):
        print("FILE NOT FOUND:", in_path)
        print("First run: python src/make_features_fd001.py")
        return

    df = pd.read_csv(in_path)

    target_col = "RUL"
    group_col = "unit_id"

    # Feature columns = everything except target and identifiers
    drop_cols = {"unit_id", "cycle", "RUL"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols]
    y = df[target_col]
    groups = df[group_col]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = XGBRegressor(
        n_estimators=800,
        max_depth=7,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=4
    )

    model.fit(X_train, y_train)

    # Save model
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "rul_xgb_fd001_fe.json")
    model.save_model(model_path)
    print("Saved model:", model_path)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5

    print("=== RUL XGB + FEATURE ENGINEERING (FD001) ===")
    print("Train rows:", len(train_idx))
    print("Test rows :", len(test_idx))
    print("MAE :", round(mae, 3))
    print("RMSE:", round(rmse, 3))

if __name__ == "__main__":
    main()