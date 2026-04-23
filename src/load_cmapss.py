import os
import pandas as pd

def load_fd_file(filepath: str) -> pd.DataFrame:
    # sep=r"\s+" => 1 veya daha fazla boşlukla ayrılmış demek
    df = pd.read_csv(filepath, sep=r"\s+", header=None)

    col_names = ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]
    col_names += [f"s{i}" for i in range(1, 22)]
    df.columns = col_names
    return df

def main():
    # proje kökü: .../PHM-Copilot
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")

    train_path = os.path.join(raw_dir, "train_FD001.txt")
    test_path  = os.path.join(raw_dir, "test_FD001.txt")
    rul_path   = os.path.join(raw_dir, "RUL_FD001.txt")

    for p in [train_path, test_path, rul_path]:
        if not os.path.exists(p):
            print("DOSYA BULUNAMADI:", p)
            return

    train_df = load_fd_file(train_path)
    test_df  = load_fd_file(test_path)
    rul_df   = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])

    print("=== FD001 SUMMARY ===")
    print("Train shape:", train_df.shape)
    print("Test shape :", test_df.shape)
    print("RUL shape  :", rul_df.shape)

    print("\nTrain head:")
    print(train_df.head(3))

if __name__ == "__main__":
    main()


    fefef