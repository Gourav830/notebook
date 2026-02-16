"""
Quick script to print the normalized class distribution of 'is_fraudulent'.
It loads the dataset, detects the label column, renames it to 'is_fraudulent' if needed,
then prints value_counts(normalize=True).
"""

import os

import pandas as pd

from . import utils
from .data_cleaning import _target_column


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = utils.resolve_dataset_path(base_dir, preferred_name="fraudTrain.csv")
    if not dataset_path:
        print("No CSV dataset found in the 'dataset' folder.")
        return

    df = utils.load_data(dataset_path)

    # Detect the target and unify the name to 'is_fraudulent'
    try:
        tgt = _target_column(df)
    except Exception:
        print("Could not automatically detect a binary target column.")
        return

    if tgt != "is_fraudulent":
        df = df.rename(columns={tgt: "is_fraudulent"})

    if "is_fraudulent" not in df.columns:
        print("Target column 'is_fraudulent' not found.")
        return

    # Print normalized value counts (class proportions)
    print("Normalized class distribution for 'is_fraudulent':")
    print(df["is_fraudulent"].value_counts(normalize=True))


if __name__ == "__main__":
    main()
