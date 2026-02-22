import os
import pandas as pd

def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    in_path = os.path.join(base_dir, "data", "processed", "train_FD001_labeled.csv")
    out_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "train_FD001_features.csv")

    if not os.path.exists(in_path):
        print("FILE NOT FOUND:", in_path)
        print("First run: python src/make_rul_labels.py")
        return

    df = pd.read_csv(in_path).sort_values(["unit_id", "cycle"]).reset_index(drop=True)

    # Base features
    base_features = ["setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]

    # Rolling window size
    w = 20

    # Create rolling mean/std and rolling slope for each feature per unit
    for col in base_features:
        # Rolling mean/std
        df[f"{col}_rm{w}"] = (
            df.groupby("unit_id")[col]
              .transform(lambda x: x.rolling(window=w, min_periods=2).mean())
        )
        df[f"{col}_rs{w}"] = (
            df.groupby("unit_id")[col]
              .transform(lambda x: x.rolling(window=w, min_periods=2).std())
        )

        # Rolling slope (simple: (last-first)/(w-1) over the rolling window)
        def rolling_slope(x: pd.Series) -> pd.Series:
            return x.rolling(window=w, min_periods=2).apply(
                lambda v: (v.iloc[-1] - v.iloc[0]) / max(1, (len(v) - 1)),
                raw=False
            )

        df[f"{col}_sl{w}"] = df.groupby("unit_id")[col].transform(rolling_slope)

    # Fill NaNs created by rolling at the beginning of each unit
    df = df.fillna(method="bfill").fillna(method="ffill")

    df.to_csv(out_path, index=False)
    print("Saved:", out_path)
    print("Shape:", df.shape)
    print("Columns:", len(df.columns))

if __name__ == "__main__":
    main()