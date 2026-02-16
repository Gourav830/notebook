import os
import glob
import random
from typing import Dict, Tuple, Optional

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend suitable for scripts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
	accuracy_score,
	precision_score,
	recall_score,
	f1_score,
	confusion_matrix,
	ConfusionMatrixDisplay,
)
import joblib


def set_seeds(seed: int = 42) -> None:
	"""Set random seeds for reproducibility."""
	random.seed(seed)
	np.random.seed(seed)


def create_output_dirs(base_dir: str) -> None:
	"""Create output directories for EDA figures, models, and metrics."""
	for sub in ["outputs/eda", "outputs/models", "outputs/metrics"]:
		path = os.path.join(base_dir, sub)
		os.makedirs(path, exist_ok=True)


def load_data(csv_path: str) -> pd.DataFrame:
	"""Load dataset from a CSV file into a pandas DataFrame.

	If a timestamp column named 'trans_date_trans_time' exists, it will be
	parsed into datetime.
	"""
	if not os.path.exists(csv_path):
		raise FileNotFoundError(f"Dataset not found at: {csv_path}")

	df = pd.read_csv(csv_path)

	# Parse timestamp if present
	if "trans_date_trans_time" in df.columns:
		try:
			df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
		except Exception:
			pass

	return df


def resolve_dataset_path(base_dir: str, preferred_name: str = "fraudTrain.csv") -> Optional[str]:
	"""Resolve dataset path, preferring a specific filename, else fallback to first CSV.

	Returns the absolute path or None if not found.
	"""
	dataset_dir = os.path.join(base_dir, "dataset")
	preferred_path = os.path.join(dataset_dir, preferred_name)
	if os.path.exists(preferred_path):
		return preferred_path

	# Fallback: first CSV in dataset directory
	candidates = glob.glob(os.path.join(dataset_dir, "*.csv"))
	if candidates:
		return candidates[0]
	return None


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
	"""Compute common classification metrics."""
	return {
		"accuracy": accuracy_score(y_true, y_pred),
		"precision": precision_score(y_true, y_pred, zero_division=0),
		"recall": recall_score(y_true, y_pred, zero_division=0),
		"f1": f1_score(y_true, y_pred, zero_division=0),
	}


def print_metrics(model_name: str, metrics: Dict[str, float]) -> None:
	"""Pretty-print evaluation metrics."""
	print(f"\n=== {model_name} Evaluation ===")
	print(f"Accuracy : {metrics['accuracy']:.4f}")
	print(f"Precision: {metrics['precision']:.4f}")
	print(f"Recall   : {metrics['recall']:.4f}")
	print(f"F1-score : {metrics['f1']:.4f}")


def plot_and_save_confusion_matrix(
	y_true: np.ndarray,
	y_pred: np.ndarray,
	title: str,
	save_path: str,
) -> None:
	"""Plot and save the confusion matrix using matplotlib."""
	cm = confusion_matrix(y_true, y_pred)
	disp = ConfusionMatrixDisplay(confusion_matrix=cm)
	fig, ax = plt.subplots(figsize=(5, 5))
	disp.plot(ax=ax, cmap="Blues")
	ax.set_title(title)
	plt.tight_layout()
	os.makedirs(os.path.dirname(save_path), exist_ok=True)
	plt.savefig(save_path)
	plt.close(fig)


def save_model(model, save_path: str) -> None:
	"""Persist a trained model to disk using joblib."""
	os.makedirs(os.path.dirname(save_path), exist_ok=True)
	joblib.dump(model, save_path)
