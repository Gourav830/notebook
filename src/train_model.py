import os
import json
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve, auc
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns

from . import utils
from .data_cleaning import basic_clean, engineer_features, _target_column
from .eda import plot_class_distribution, plot_amount_histograms, plot_top_categories


# --- Visualization helpers (beginner-friendly) ---
def _ensure_dir(path: str) -> None:
	os.makedirs(path, exist_ok=True)


def plot_confusion_matrix(y_true, y_pred, title: str, save_path: str) -> None:
	"""Create and save a confusion matrix heatmap using seaborn.

	Args:
	    y_true: Array of true labels (0/1)
	    y_pred: Array of predicted labels (0/1)
	    title: Plot title (e.g., "Confusion Matrix - Logistic Regression")
	    save_path: File path to save the PNG image
	"""
	cm = confusion_matrix(y_true, y_pred)
	plt.figure(figsize=(5, 4))
	sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
	            xticklabels=["Non-Fraud", "Fraud"],
	            yticklabels=["Non-Fraud", "Fraud"])
	plt.title(title)
	plt.xlabel("Predicted")
	plt.ylabel("Actual")
	plt.tight_layout()
	plt.savefig(save_path)
	plt.close()


def plot_roc_curve(y_true, y_proba, title: str, save_path: str) -> None:
	"""Create and save ROC curve using matplotlib and seaborn styles.

	Args:
	    y_true: Array of true labels (0/1)
	    y_proba: Predicted probabilities for the positive class (shape: [n_samples])
	    title: Plot title (e.g., "ROC Curve - XGBoost")
	    save_path: File path to save the PNG image
	"""
	fpr, tpr, _ = roc_curve(y_true, y_proba)
	roc_auc = auc(fpr, tpr)
	plt.figure(figsize=(5, 4))
	plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
	plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Baseline")
	plt.xlabel("False Positive Rate")
	plt.ylabel("True Positive Rate")
	plt.title(title)
	plt.legend(loc="lower right")
	plt.tight_layout()
	plt.savefig(save_path)
	plt.close()


def main() -> None:
	"""Beginner-friendly, anti-leakage pipeline for fraud detection.

	Key steps:
	1) Load and clean data
	2) Drop ID columns and fraud_type (leakage)
	3) Use meaningful features only
	4) Encode categoricals (OneHot) and scale numeric (fit on train)
	5) Apply SMOTE on training set
	6) Train RandomForest (class_weight balanced, n_estimators=200)
	7) Evaluate and save outputs
	"""

	# Resolve project base directory (one level above 'src')
	base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
	# Resolve dataset path (prefer 'fraudTrain.csv', fallback to first CSV found)
	dataset_path = utils.resolve_dataset_path(base_dir, preferred_name="fraudTrain.csv")
	if not dataset_path:
		raise FileNotFoundError(
			"No CSV dataset found in the 'dataset' folder. Please add 'fraudTrain.csv'."
		)

	# Set seeds and create output folders
	utils.set_seeds(42)
	utils.create_output_dirs(base_dir)

	# 1. Load
	print(f"Loading data from: {dataset_path}")
	df = utils.load_data(dataset_path)
	print(f"Loaded shape: {df.shape}")

	# 2. Clean + light feature engineering
	df = basic_clean(df)
	df = engineer_features(df)

	# 1) Drop irrelevant ID columns
	id_cols = [
		"transaction_id",
		"customer_id",
		"merchant_id",
		"trans_num",  # alt name sometimes present
		"Unnamed: 0",
	]
	df = df.drop(columns=[c for c in id_cols if c in df.columns])

	# 2) Remove fraud_type columns (prevent label leakage)
	leakage_cols = [c for c in df.columns if c == "fraud_type" or c.startswith("fraud_type_")]
	if leakage_cols:
		df = df.drop(columns=leakage_cols)

	# Ensure target column is 'is_fraudulent' and not in features
	try:
		detected_target = _target_column(df)
	except Exception:
		detected_target = None
	if detected_target and detected_target != "is_fraudulent":
		df = df.rename(columns={detected_target: "is_fraudulent"})
	if "is_fraudulent" not in df.columns:
		raise ValueError("Target column 'is_fraudulent' not found. Please ensure it exists.")
	target_col = "is_fraudulent"

	# 3. EDA (saved under outputs/eda)
	eda_dir = os.path.join(base_dir, "outputs", "eda")
	plot_class_distribution(df, target_col, eda_dir)
	plot_amount_histograms(df, target_col, eda_dir)
	plot_top_categories(df, eda_dir)
	print(f"EDA figures saved to: {eda_dir}")

	# 3) Create/ensure 'transaction_time' numeric feature
	if "transaction_time" not in df.columns:
		if "trans_date_trans_time" in df.columns:
			# Parse to datetime then use hour-of-day
			df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
			df["transaction_time"] = df["trans_date_trans_time"].dt.hour.fillna(0).astype(int)
		elif "unix_time" in df.columns:
			df["transaction_time"] = pd.to_numeric(df["unix_time"], errors="coerce").fillna(0)
		else:
			df["transaction_time"] = 0
	else:
		# If it exists but is string, parse to datetime then take hour
		if df["transaction_time"].dtype == object:
			parsed = pd.to_datetime(df["transaction_time"], errors="coerce")
			if parsed.notna().any():
				df["transaction_time"] = parsed.dt.hour.fillna(0).astype(int)
			else:
				# Try numeric coercion; fallback to 0
				df["transaction_time"] = pd.to_numeric(df["transaction_time"], errors="coerce").fillna(0)

	# 4) Select meaningful features only
	numeric_features: List[str] = ["amount", "transaction_time", "customer_age"]
	categorical_features: List[str] = ["card_type", "location", "purchase_category"]
	num_available = [c for c in numeric_features if c in df.columns]
	cat_available = [c for c in categorical_features if c in df.columns]
	X = df[num_available + cat_available].copy()
	# Ensure numeric columns are numeric dtypes
	for col in num_available:
		if X[col].dtype == object:
			X[col] = pd.to_numeric(X[col], errors="coerce")
	# Final numeric list used in scaler (drop any non-numeric leftovers)
	num_used = [c for c in num_available if pd.api.types.is_numeric_dtype(X[c])]
	y_raw = df[target_col]

	# Map target to 0/1 integers
	if y_raw.dtype == "object" or str(y_raw.dtype).startswith("category"):
		uniques = list(y_raw.dropna().unique())
		if len(uniques) == 2:
			mapping = {uniques[0]: 0, uniques[1]: 1}
			y = y_raw.map(mapping).astype(int)
		else:
			y = (y_raw.astype(str).str.lower().isin(["1", "true", "fraud", "yes"]).astype(int))
	else:
		y = y_raw.astype(int)

	print(f"Feature columns (original): {num_available + cat_available}")

	# 5) Train/test split with stratification
	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=0.2, random_state=42, stratify=y
	)
	# 6) Preprocess: scale numeric, one-hot categorical (fit only on train)
	numeric_transformer = StandardScaler()
	categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
	preprocessor = ColumnTransformer(
		transformers=[
			("num", numeric_transformer, num_used),
			("cat", categorical_transformer, cat_available),
		],
		remainder="drop",
	)
	X_train_proc = preprocessor.fit_transform(X_train)
	X_test_proc = preprocessor.transform(X_test)

	# Print transformed feature names for verification (no leakage columns)
	try:
		feature_names = list(preprocessor.get_feature_names_out())
		print("Transformed feature names:")
		print(feature_names)
		assert not any("fraud_type" in name for name in feature_names)
	except Exception:
		pass

	# 7) Apply SMOTE only on training data
	smote = SMOTE(random_state=42)
	X_train_bal, y_train_bal = smote.fit_resample(X_train_proc, y_train)

	# 8) Define models (balanced class weights)
	rf = RandomForestClassifier(
		n_estimators=300,
		max_depth=10,
		min_samples_split=5,
		class_weight="balanced",
		random_state=42,
		n_jobs=-1,
	)
	lr = LogisticRegression(
		class_weight="balanced",
		max_iter=1000,
		solver="liblinear",
		random_state=42,
	)

	# Cross-validation (5-fold) on oversampled training for stability
	cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
	rf_cv_recall = cross_val_score(rf, X_train_bal, y_train_bal, scoring="recall", cv=cv, n_jobs=-1)
	rf_cv_rocauc = cross_val_score(rf, X_train_bal, y_train_bal, scoring="roc_auc", cv=cv, n_jobs=-1)
	lr_cv_recall = cross_val_score(lr, X_train_bal, y_train_bal, scoring="recall", cv=cv, n_jobs=-1)
	lr_cv_rocauc = cross_val_score(lr, X_train_bal, y_train_bal, scoring="roc_auc", cv=cv, n_jobs=-1)

	print("\nCross-validation (5-fold) averages on training set:")
	print(f"RandomForest - Recall: {rf_cv_recall.mean():.4f}, ROC-AUC: {rf_cv_rocauc.mean():.4f}")
	print(f"LogisticReg  - Recall: {lr_cv_recall.mean():.4f}, ROC-AUC: {lr_cv_rocauc.mean():.4f}")

	# Fit models on oversampled training data
	rf.fit(X_train_bal, y_train_bal)
	lr.fit(X_train_bal, y_train_bal)

	# 9) Evaluate RandomForest
	rf_preds = rf.predict(X_test_proc)
	rf_metrics = utils.evaluate_predictions(y_test, rf_preds)
	utils.print_metrics("Random Forest", rf_metrics)
	try:
		rf_proba = rf.predict_proba(X_test_proc)[:, 1]
		rf_roc = roc_auc_score(y_test, rf_proba)
		print(f"ROC-AUC  : {rf_roc:.4f}")
	except Exception:
		pass
	utils.plot_and_save_confusion_matrix(
		y_test,
		rf_preds,
		title="Random Forest Confusion Matrix",
		save_path=os.path.join(base_dir, "outputs", "metrics", "confusion_rf.png"),
	)

	# Evaluate Logistic Regression
	lr_preds = lr.predict(X_test_proc)
	lr_metrics = utils.evaluate_predictions(y_test, lr_preds)
	utils.print_metrics("Logistic Regression", lr_metrics)
	try:
		lr_proba = lr.predict_proba(X_test_proc)[:, 1]
		lr_roc = roc_auc_score(y_test, lr_proba)
		print(f"ROC-AUC  : {lr_roc:.4f}")
	except Exception:
		pass
	utils.plot_and_save_confusion_matrix(
		y_test,
		lr_preds,
		title="Logistic Regression Confusion Matrix",
		save_path=os.path.join(base_dir, "outputs", "metrics", "confusion_lr.png"),
	)

	# === XGBoost Evaluation ===
	# XGBoost is effective for tabular fraud data: it models non-linear
	# relationships, handles sparse one-hot features well, and we can
	# counter class imbalance via 'scale_pos_weight'.
	# Calculate scale_pos_weight from y_train (neg/pos) to handle imbalance
	neg = int(np.sum(y_train == 0))
	pos = int(np.sum(y_train == 1))
	scale_pos_weight = neg / max(pos, 1)

	# Initialize XGBoost with small-dataset-friendly parameters
	xgb = XGBClassifier(
		n_estimators=300,
		max_depth=4,
		learning_rate=0.05,
		subsample=0.8,
		colsample_bytree=0.8,
		scale_pos_weight=scale_pos_weight,
		random_state=42,
		eval_metric="logloss",
	)

	# Train on the SAME preprocessed training set (no re-processing)
	xgb.fit(X_train_proc, y_train)

	# Predictions
	xgb_preds = xgb.predict(X_test_proc)
	try:
		xgb_proba = xgb.predict_proba(X_test_proc)[:, 1]
	except Exception:
		xgb_proba = None

	# Metrics (same style)
	xgb_metrics = utils.evaluate_predictions(y_test, xgb_preds)
	utils.print_metrics("XGBoost", xgb_metrics)
	if xgb_proba is not None:
		try:
			xgb_roc = roc_auc_score(y_test, xgb_proba)
			print(f"ROC-AUC  : {xgb_roc:.4f}")
		except Exception:
			pass
	utils.plot_and_save_confusion_matrix(
		y_test,
		xgb_preds,
		title="XGBoost Confusion Matrix",
		save_path=os.path.join(base_dir, "outputs", "metrics", "confusion_xgb.png"),
	)

	# --- Visualization block: Confusion matrices + combined ROC (BEGIN) ---
	# Create plots output directory
	plots_dir = os.path.join(base_dir, "outputs", "plots")
	_ensure_dir(plots_dir)

	# Alias variables to match requested names (no retraining)
	y_pred_rf = rf_preds
	y_pred_lr = lr_preds
	y_pred_xgb = xgb_preds
	try:
		y_prob_rf = rf.predict_proba(X_test_proc)[:, 1]
	except Exception:
		y_prob_rf = None
	try:
		y_prob_lr = lr.predict_proba(X_test_proc)[:, 1]
	except Exception:
		y_prob_lr = None
	try:
		y_prob_xgb = xgb.predict_proba(X_test_proc)[:, 1]
	except Exception:
		y_prob_xgb = None

	# 1) Confusion Matrices (clear labels: Non-Fraud / Fraud)
	plot_confusion_matrix(
		y_test,
		y_pred_lr,
		title="Confusion Matrix - Logistic Regression",
		save_path=os.path.join(plots_dir, "confusion_matrix_logistic.png"),
	)
	plot_confusion_matrix(
		y_test,
		y_pred_rf,
		title="Confusion Matrix - Random Forest",
		save_path=os.path.join(plots_dir, "confusion_matrix_random_forest.png"),
	)
	plot_confusion_matrix(
		y_test,
		y_pred_xgb,
		title="Confusion Matrix - XGBoost",
		save_path=os.path.join(plots_dir, "confusion_matrix_xgboost.png"),
	)

	# 2) Combined ROC Curve comparison (all models on one figure)
	plt.figure(figsize=(6, 5))
	plotted = False
	if y_prob_lr is not None:
		fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
		auc_lr = auc(fpr_lr, tpr_lr)
		plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC={auc_lr:.3f})")
		plotted = True
	if y_prob_rf is not None:
		fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
		auc_rf = auc(fpr_rf, tpr_rf)
		plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={auc_rf:.3f})")
		plotted = True
	if y_prob_xgb is not None:
		fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_prob_xgb)
		auc_xgb = auc(fpr_xgb, tpr_xgb)
		plt.plot(fpr_xgb, tpr_xgb, label=f"XGBoost (AUC={auc_xgb:.3f})")
		plotted = True
	# Baseline diagonal
	plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Baseline")
	plt.xlabel("False Positive Rate")
	plt.ylabel("True Positive Rate")
	plt.title("ROC Curve Comparison")
	plt.legend(loc="lower right")
	plt.tight_layout()
	plt.savefig(os.path.join(plots_dir, "roc_curve_comparison.png"))
	plt.close()
	# --- Visualization block (END) ---

	# 10) Save models and preprocessor
	utils.save_model(rf, os.path.join(base_dir, "outputs", "models", "random_forest.joblib"))
	utils.save_model(lr, os.path.join(base_dir, "outputs", "models", "log_reg.joblib"))
	utils.save_model(xgb, os.path.join(base_dir, "outputs", "models", "xgb_model.joblib"))
	utils.save_model(preprocessor, os.path.join(base_dir, "outputs", "models", "preprocessor.joblib"))

	print(f"Models saved to: {os.path.join(base_dir, 'outputs', 'models')}")
	print("Training pipeline completed with no leakage and meaningful features.")


if __name__ == "__main__":
	main()
