"""
Beginner-friendly example: Handle class imbalance with SMOTE.

Steps:
- Load dataset
- Basic cleaning and simple feature engineering
- Split into features (X) and target (y)
- Train-test split
- Apply SMOTE ONLY on the training set
- Show class counts before/after SMOTE
"""

import os

from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from . import utils
from .data_cleaning import basic_clean, engineer_features, prepare_features, _target_column


def main() -> None:
    # Resolve paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "dataset", "fraudTrain.csv")

    # Load and clean
    df = utils.load_data(csv_path)
    df = basic_clean(df)
    df = engineer_features(df)

    # Prepare features and target
    X, y = prepare_features(df)
    target_col = _target_column(df)
    print(f"Target column: {target_col}")
    print(f"Feature shape: {X.shape}, Target shape: {y.shape}")

    # Train-test split with stratify so class ratios are preserved in the split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Show class distribution before SMOTE (training set only)
    print("\nClass counts BEFORE SMOTE (train):")
    print(y_train.value_counts())

    # Apply SMOTE on the training data only
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    # Show class distribution after SMOTE
    print("\nClass counts AFTER SMOTE (train):")
    print(y_train_res.value_counts())

    # Note: Use X_train_res, y_train_res to train your model.
    # Keep X_test, y_test untouched for unbiased evaluation.


if __name__ == "__main__":
    main()
