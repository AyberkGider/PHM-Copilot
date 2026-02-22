import os
import pandas as pd

def load_fd_file(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, sep=r"\s+", header=None)
    col_names = ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]
    col_names += [f"s{i}" for i in range(1, 22)]
    df.columns = col_names
    return df

def add_train_rul(train_df: pd.DataFrame) -> pd.DataFrame:
    # Last cycle for each unit (last record before crash)
    max_cycle = train_df.groupby("unit_id")["cycle"].max().reset_index()
    max_cycle = max_cycle.rename(columns={"cycle": "max_cycle"})

    merged = train_df.merge(max_cycle, on="unit_id", how="left")
    merged["RUL"] = merged["max_cycle"] - merged["cycle"]
    merged = merged.drop(columns=["max_cycle"])
    return merged

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")
    processed_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    train_path = os.path.join(raw_dir, "train_FD001.txt")
    out_path = os.path.join(processed_dir, "train_FD001_labeled.csv")

    if not os.path.exists(train_path):
        print("FILE NOT FOUND:", train_path)
        return

    train_df = load_fd_file(train_path)
    train_labeled = add_train_rul(train_df)

    # Savee
    train_labeled.to_csv(out_path, index=False)

    # Controller
    print("Saved:", out_path)
    print("Shape:", train_labeled.shape)
    print("RUL min/max:", train_labeled["RUL"].min(), train_labeled["RUL"].max())

    # Example for a unit: RUL = 0 at the last cycle
    example_unit = int(train_labeled["unit_id"].iloc[0])
    last_rows = train_labeled[train_labeled["unit_id"] == example_unit].tail(3)
    print("\nExample unit_id =", example_unit, "(last 3 rows)")
    print(last_rows[["unit_id", "cycle", "RUL"]])

if __name__ == "__main__":
    main()