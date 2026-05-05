import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import seaborn as sns
from pathlib import Path

# Configure default styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 100


def get_csv_path(filename: str) -> Path:
    """Resolve a CSV filename to its absolute path in the csvs directory."""
    # Assuming this file is at: app/ml/data/analysis/notebooks/notebook_utils.py
    # and the csvs are at: app/ml/data/csvs/
    base_dir = Path(__file__).resolve().parents[2]
    return base_dir / "csvs" / filename


def load_stage_csv(filename: str) -> pd.DataFrame:
    """Load a pipeline CSV output."""
    path = get_csv_path(filename)
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV artifact: {path}")
    return pd.read_csv(path)


def plot_missing_heatmap(
    df: pd.DataFrame, title: str = "Missing Values Heatmap"
) -> None:
    """Plot a seaborn heatmap showing where values are missing."""
    plt.figure(figsize=(12, 6))
    missing = df.isnull()
    if not missing.any().any():
        plt.text(0.5, 0.5, "No Missing Values", ha="center", va="center", fontsize=14)
        plt.axis("off")
    else:
        sns.heatmap(missing, cbar=False, cmap="viridis", yticklabels=False)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_class_distribution(
    series: pd.Series, title: str = "Class Distribution"
) -> None:
    """Plot a bar chart of class counts with percentages."""
    plt.figure(figsize=(10, 5))
    counts = series.value_counts(dropna=False)
    percs = series.value_counts(dropna=False, normalize=True) * 100

    ax = sns.barplot(x=counts.index.astype(str), y=counts.values)
    for i, p in enumerate(ax.patches):
        if not isinstance(p, Rectangle):
            continue
        height = p.get_height()
        ax.text(
            p.get_x() + p.get_width() / 2.0,
            height + (height * 0.02),
            f"{int(height)}\n({percs.iloc[i]:.1f}%)",
            ha="center",
        )

    plt.title(title)
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_numeric_distributions(
    df: pd.DataFrame,
    columns: list[str],
    title: str = "Numeric Feature Distributions",
    cols_per_row: int = 3,
) -> None:
    """Plot histograms + KDE for multiple numeric columns."""
    valid_cols = [
        c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not valid_cols:
        print("No valid numeric columns found.")
        return

    rows = (len(valid_cols) + cols_per_row - 1) // cols_per_row
    fig, axes = plt.subplots(rows, cols_per_row, figsize=(5 * cols_per_row, 4 * rows))
    if rows == 1 and cols_per_row == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, col in enumerate(valid_cols):
        sns.histplot(x=df[col].dropna(), kde=True, ax=axes[i])
        axes[i].set_title(col)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, y=1.02)
    plt.tight_layout()
    plt.show()


def plot_text_length_distribution(
    df: pd.DataFrame,
    columns: list[str],
    title: str = "Text Character Length Distributions",
) -> None:
    """Plot distributions of character lengths for text columns."""
    valid_cols = [c for c in columns if c in df.columns]
    if not valid_cols:
        return

    lengths = pd.DataFrame()
    for col in valid_cols:
        lengths[col] = df[col].astype(str).str.len()

    plt.figure(figsize=(12, 6))
    for col in valid_cols:
        sns.kdeplot(x=lengths[col].dropna(), label=col, fill=True, alpha=0.3)

    plt.title(title)
    plt.xlabel("Character Count")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary dataframe with dtypes, missing counts, and unique values."""
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes,
            "missing_count": df.isnull().sum(),
            "missing_percent": (df.isnull().sum() / len(df) * 100).round(2),
            "unique_count": df.nunique(),
        }
    )

    # Add a sample value for context
    if len(df) > 0:
        summary["sample_value"] = df.iloc[0].values
    else:
        summary["sample_value"] = np.nan

    return summary


def compare_shapes(
    before_df: pd.DataFrame, after_df: pd.DataFrame, stage_name: str
) -> None:
    """Print shape and column differences between stages."""
    print(f"--- {stage_name} Shape Comparison ---")
    print(f"Before: {before_df.shape[0]} rows, {before_df.shape[1]} columns")
    print(f"After : {after_df.shape[0]} rows, {after_df.shape[1]} columns")

    row_diff = after_df.shape[0] - before_df.shape[0]
    if row_diff > 0:
        print(f"Row changes: +{row_diff} rows added")
    elif row_diff < 0:
        print(f"Row changes: {row_diff} rows removed")
    else:
        print("Row changes: no change")

    added_cols = set(after_df.columns) - set(before_df.columns)
    removed_cols = set(before_df.columns) - set(after_df.columns)

    if added_cols:
        print(f"Columns added: {', '.join(added_cols)}")
    if removed_cols:
        print(f"Columns removed: {', '.join(removed_cols)}")
    print("-" * 50)
