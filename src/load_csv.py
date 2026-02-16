"""
Beginner-friendly script to load a CSV file using pandas.
- Checks if the file exists
- Handles read errors
- Prints dataset shape, columns, and first 5 rows
"""

import os
import pandas as pd


def main() -> None:
    # Locate the CSV inside the project 'dataset' folder
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "dataset", "fraudTrain.csv")

    # Check if the file exists before trying to read
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        print("Please make sure 'fraudTrain.csv' is placed in the 'dataset' folder.")
        return

    # Try reading the CSV using pandas
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print("An error occurred while reading the CSV file:")
        print(e)
        return

    # Print basic information for a quick look
    print("\nDataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print("Columns:")
    print(list(df.columns))
    print("\nFirst 5 rows:")
    print(df.head())


if __name__ == "__main__":
    main()
