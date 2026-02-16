from typing import Tuple, List

import numpy as np
import pandas as pd
# Max categories to one-hot encode; prevents exploding feature space
MAX_CARDINALITY: int = 50



def _fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
	"""Fill missing numeric values with median and categorical with mode."""
	df = df.copy()
	numeric_cols = df.select_dtypes(include=[np.number]).columns
	cat_cols = df.select_dtypes(include=["object", "category"]).columns

	for col in numeric_cols:
		df[col] = df[col].fillna(df[col].median())
	for col in cat_cols:
		if df[col].isna().any():
			df[col] = df[col].fillna(df[col].mode().iloc[0])
	return df


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
	"""Apply simple, beginner-friendly cleaning steps."""
	df = df.copy()
	# Remove exact duplicates
	df = df.drop_duplicates()

	# Fill missing values
	df = _fill_missing_values(df)

	return df


# Common unnecessary ID/timestamp columns to drop if present
UNNECESSARY_COLUMNS: List[str] = [
	"trans_num",
	"trans_date_trans_time",
	"unix_time",
	"Unnamed: 0",
]


def drop_unnecessary(df: pd.DataFrame) -> pd.DataFrame:
	"""Drop common ID/timestamp columns when present."""
	df = df.copy()
	drop_cols = [c for c in UNNECESSARY_COLUMNS if c in df.columns]
	if drop_cols:
		df = df.drop(columns=drop_cols)
	return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
	"""Create simple, interpretable features.

	- Extract hour of day from 'trans_date_trans_time' if present
	- Log-transform 'amount' to reduce skew (if present)
	"""
	df = df.copy()
	if "trans_date_trans_time" in df.columns and pd.api.types.is_datetime64_any_dtype(df["trans_date_trans_time"]):
		df["hour"] = df["trans_date_trans_time"].dt.hour

	if "amount" in df.columns:
		df["amount_log"] = np.log1p(df["amount"])

	return df


def _target_column(df: pd.DataFrame) -> str:
	"""Determine the target column name with common fallbacks and simple heuristics.

	Preferred names are checked first; if none are found, we look for a binary
	column (exactly 2 unique values), which is common for fraud labels.
	"""
	preferred = [
		"is_fraud",
		"Class",
		"isFraud",
		"fraud",
		"label",
		"target",
		"is_scam",
		"scam",
	]
	for name in preferred:
		if name in df.columns:
			return name

	# Heuristic: any column with exactly two unique values (binary label)
	for col in df.columns:
		unique_vals = df[col].dropna().unique()
		if len(unique_vals) == 2:
			return col

	raise ValueError(
		"Target column not found. Expected a binary label such as 'is_fraud' or 'Class'."
	)


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
	"""Prepare X (features) and y (target) with simple one-hot encoding.

	This function aims to keep things beginner-friendly by:
	- Selecting a small set of intuitive numeric features
	- One-hot encoding a couple of categorical features if present
	"""
	df = df.copy()

	target = _target_column(df)
	y_raw = df[target]
	df_features = df.drop(columns=[target])

	# Map object/category binary labels to 0/1 if needed
	if y_raw.dtype == "object" or str(y_raw.dtype).startswith("category"):
		uniques = list(pd.Series(y_raw.dropna()).unique())
		if len(uniques) == 2:
			mapping = {uniques[0]: 0, uniques[1]: 1}
			y = y_raw.map(mapping).astype(int)
		else:
			# Fallback: label encode then cast to int
			y = pd.factorize(y_raw)[0].astype(int)
	else:
		# Numeric: ensure integer type
		y = y_raw.astype(int)

	# Select numeric features (include bools) and drop constant columns
	num_cols_all: List[str] = list(
		df_features.select_dtypes(include=[np.number, "bool"]).columns
	)
	num_cols: List[str] = [c for c in num_cols_all if df_features[c].nunique() > 1]

	# Encode low-cardinality categoricals (avoid high-cardinality IDs)
	# Encode low-cardinality categoricals (drop constants)
	cat_cols_all: List[str] = list(
		df_features.select_dtypes(include=["object", "category"]).columns
	)
	low_card_cat: List[str] = [
		c for c in cat_cols_all
		if 1 < df_features[c].nunique() <= MAX_CARDINALITY
	]
	X_num = df_features[num_cols] if num_cols else pd.DataFrame(index=df.index)
	X_cat = pd.get_dummies(df_features[low_card_cat], drop_first=True) if low_card_cat else pd.DataFrame(index=df.index)

	# Combine
	X = pd.concat([X_num, X_cat], axis=1)

	return X, y
