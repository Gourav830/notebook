"""
Beginner-friendly data cleaning script for credit card fraud dataset using pandas.

Tasks:
- Check missing values
- Remove duplicate rows
- Convert categorical columns using label encoding
- Drop unnecessary columns (e.g., transaction ID or timestamp if not useful)
- Display cleaned dataset info
"""

import os
from typing import List

import pandas as pd
from sklearn.preprocessing import LabelEncoder


UNNECESSARY_COLUMNS: List[str] = [
    # Common ID/timestamp columns found in fraud datasets
    "trans_num",                # transaction ID string
    "trans_date_trans_time",   # timestamp
    "unix_time",               # numeric timestamp
    "Unnamed: 0",              # stray index column
]


def label_encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label-encode all object/category columns so each unique value becomes an integer.
    This is a simple way to convert text columns to numbers for beginner workflows.
    """
    df = df.copy()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def main() -> None:
    # Build the path to the CSV file inside the project 'dataset' folder
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "dataset", "fraudTrain.csv")

    # 1) Check file exists
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        print("Please place 'fraudTrain.csv' in the 'dataset' folder.")
        return

    # 2) Load data with pandas
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print("Error reading CSV:", e)
        return

    print("\n=== Original Dataset Info ===")
    print(f"Shape: {df.shape}")
    print("Columns:", list(df.columns))

    # 3) Check missing values
    print("\nMissing values per column:")
    print(df.isna().sum().sort_values(ascending=False))

    # 4) Remove duplicate rows
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    print(f"\nRemoved duplicates: {before - after} rows")

    # 5) Drop unnecessary columns if present
    drop_cols = [c for c in UNNECESSARY_COLUMNS if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
        print(f"Dropped columns: {drop_cols}")
    else:
        print("No unnecessary columns found to drop.")

    # 6) Convert categorical columns using label encoding
    df = label_encode_categoricals(df)

    # 7) Show cleaned dataset info
    print("\n=== Cleaned Dataset Info ===")
    print(f"Shape: {df.shape}")
    print("Columns:", list(df.columns))
    print("\nData types:")
    print(df.dtypes)
    print("\nFirst 5 rows:")
    print(df.head())

    # Optional: save cleaned dataset (commented for beginners to decide)
    # cleaned_path = os.path.join(base_dir, "dataset", "fraudTrain_cleaned.csv")
    # df.to_csv(cleaned_path, index=False)
    # print(f"\nSaved cleaned dataset to: {cleaned_path}")


if __name__ == "__main__":
    main()
