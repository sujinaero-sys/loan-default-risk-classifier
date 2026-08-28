import pandas as pd
from pathlib import Path


RAW_DIR = Path("data/raw")


def load_raw_data(filename="cs-training.csv"):
    path = RAW_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. "
            "Place the CSV file inside data/raw/."
        )

    df = pd.read_csv(path)

    print("=" * 60)
    print("LOAN DEFAULT DATASET")
    print("=" * 60)

    print(f"Shape: {df.shape}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nTarget distribution:")

    if "SeriousDlqin2yrs" in df.columns:
        print(df["SeriousDlqin2yrs"].value_counts())

        print("\nTarget percentage:")
        print(
            df["SeriousDlqin2yrs"]
            .value_counts(normalize=True)
            .mul(100)
        )

    return df


if __name__ == "__main__":
    load_raw_data()