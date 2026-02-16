"""
Beginner-friendly EDA runner for the fraud detection dataset.
Creates:
- Class distribution bar chart
- Histograms for numeric features
- Correlation heatmap (numeric features)

Uses matplotlib and seaborn, with simple printed explanations.
"""

import os

from . import utils
from .data_cleaning import _target_column
from .eda import (
    plot_class_distribution,
    plot_numeric_histograms,
    plot_correlation_heatmap,
)


def main() -> None:
    # Resolve paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "dataset", "fraudTrain.csv")
    eda_dir = os.path.join(base_dir, "outputs", "eda")

    # Load dataset
    print("Loading dataset for EDA...")
    df = utils.load_data(csv_path)
    print(f"Loaded shape: {df.shape}")

    # Detect target column
    try:
        target_col = _target_column(df)
    except Exception:
        # If not found, default to 'is_fraud' for typical datasets
        target_col = "is_fraud"
        print("Target column not found automatically; assuming 'is_fraud'.")

    # Class distribution
    print("\n1) Class Distribution: Shows how many fraud vs non-fraud cases.")
    plot_class_distribution(df, target_col, eda_dir)
    print(f"Saved: {os.path.join(eda_dir, 'class_distribution.png')}")

    # Numeric histograms
    print("\n2) Numeric Histograms: Quick look at the spread of each numeric feature.")
    plot_numeric_histograms(df, eda_dir)
    print(f"Saved histograms to: {os.path.join(eda_dir, 'hists')}")

    # Correlation heatmap
    print("\n3) Correlation Heatmap: Strength of linear relationships between numeric features.")
    plot_correlation_heatmap(df, eda_dir, target_col)
    print(f"Saved: {os.path.join(eda_dir, 'correlation_heatmap.png')}")

    print("\nEDA complete! Check the outputs/eda folder for images.")


if __name__ == "__main__":
    main()
