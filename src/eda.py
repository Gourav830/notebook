import os
from typing import Optional, List

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving images in scripts
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_class_distribution(df: pd.DataFrame, target_col: str, save_dir: str) -> None:
    """Bar plot showing counts of each class."""
    counts = df[target_col].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    counts.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518"])  # blue/orange
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title("Class Distribution")
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "class_distribution.png"))
    plt.close(fig)


def plot_amount_histograms(df: pd.DataFrame, target_col: str, save_dir: str) -> None:
    """Histograms of transaction amounts by class if 'amount' exists."""
    if "amount" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    df[df[target_col] == 0]["amount"].plot(kind="hist", bins=50, alpha=0.6, label="Not Fraud", ax=ax)
    df[df[target_col] == 1]["amount"].plot(kind="hist", bins=50, alpha=0.6, label="Fraud", ax=ax)
    ax.set_xlabel("Amount")
    ax.set_title("Amount Distribution by Class")
    ax.legend()
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "amount_by_class.png"))
    plt.close(fig)


def plot_top_categories(df: pd.DataFrame, save_dir: str, category_col: str = "category", top_n: int = 15) -> None:
    """Bar plot of top N categories if the column exists."""
    if category_col not in df.columns:
        return
    counts = df[category_col].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax, color="#4C78A8")
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    ax.set_title(f"Top {top_n} Categories")
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "top_categories.png"))
    plt.close(fig)


def plot_numeric_histograms(df: pd.DataFrame, save_dir: str, bins: int = 40) -> None:
    """Plot simple histograms for all numeric features.

    Saves one image per feature to keep the output beginner-friendly.
    """
    num_cols: List[str] = list(df.select_dtypes(include=["number"]).columns)
    if not num_cols:
        return
    out_dir = os.path.join(save_dir, "hists")
    os.makedirs(out_dir, exist_ok=True)
    for col in num_cols:
        fig, ax = plt.subplots(figsize=(5, 4))
        df[col].plot(kind="hist", bins=bins, ax=ax, color="#4C78A8", alpha=0.8)
        ax.set_title(f"Histogram: {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"hist_{col}.png"))
        plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, save_dir: str, target_col: Optional[str] = None) -> None:
    """Plot a correlation heatmap for numeric features using seaborn.

    If a target column is provided and numeric, it will be included.
    """
    num_cols = list(df.select_dtypes(include=["number"]).columns)
    if not num_cols:
        return
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, ax=ax, cmap="Blues", annot=False)
    ax.set_title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "correlation_heatmap.png"))
    plt.close(fig)
