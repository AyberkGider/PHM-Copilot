import os
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def load_fd_file(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, sep=r"\s+", header=None)
    col_names = ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]
    col_names += [f"s{i}" for i in range(1, 22)]
    df.columns = col_names
    return df

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")
    processed_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    train_path = os.path.join(raw_dir, "train_FD001.txt")
    if not os.path.exists(train_path):
        print("FILE NOT FOUND:", train_path)
        return

    df = load_fd_file(train_path)

    # Features
    feature_cols = ["setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]
    X = df[feature_cols].copy()

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit Isolation Forest
    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42,
        n_jobs=4
    )
    model.fit(X_scaled)

    # sklearn: score_samples -> higher = more normal
    # We reverse it for making it "Anomaly Score" : higher = more anomalous
    normal_score = model.score_samples(X_scaled)
    df["anomaly_score"] = -normal_score

    out_path = os.path.join(processed_dir, "train_FD001_with_anomaly.csv")
    df.to_csv(out_path, index=False)

    print("Saved:", out_path)
    print("Anomaly score min/max:", df["anomaly_score"].min(), df["anomaly_score"].max())

    #Control: Does the score increase at the last parts?
    unit0 = int(df["unit_id"].iloc[0])
    tail = df[df["unit_id"] == unit0].tail(5)[["unit_id", "cycle", "anomaly_score"]]
    print("\nExample unit tail:")
    print(tail)


if __name__ == "__main__":
    main()