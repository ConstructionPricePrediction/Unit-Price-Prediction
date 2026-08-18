from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prediction.features import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    load_processed_data,
    prepare_training_frame,
)
from prediction.training_config import DEFAULT_CONFIG


FEATURE_VISUALIZATION_DIR = Path("prediction/artifacts/feature_visualizations")
SCATTER_SAMPLE_SIZE = 50_000
MIN_ITEM_DESCRIPTION_ROWS = 25
TOP_N = 25
BAR_COLOR = "#3b82f6"
ALT_BAR_COLOR = "#14b8a6"
ACCENT_COLOR = "#f97316"
GRID_COLOR = "#d8dee9"


def main() -> None:
    paths = generate_feature_visualizations()
    print(
        json.dumps({"feature_visualizations": [str(path) for path in paths]}, indent=2)
    )


def generate_feature_visualizations(
    output_dir: Path = FEATURE_VISUALIZATION_DIR,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_feature_frame()
    item_stats = item_description_stats(frame)

    paths = [
        plot_unit_price_distribution_by_unit(frame, output_dir),
        plot_item_family_price_distribution(frame, output_dir),
        plot_item_description_price_variance(item_stats, output_dir),
        plot_item_description_price_spread(item_stats, output_dir),
        plot_quantity_vs_unit_price_by_family(frame, output_dir),
        plot_price_by_quantity_bucket(frame, output_dir),
        plot_agency_unit_price_heatmap(frame, output_dir),
        plot_feature_missingness(frame, output_dir),
        plot_item_support_vs_variance(item_stats, output_dir),
        plot_top_item_descriptions(frame, output_dir),
    ]

    item_stats_path = output_dir / "item_description_price_variance.csv"
    item_stats.to_csv(item_stats_path, index=False)
    paths.append(item_stats_path)

    summary_path = output_dir / "feature_visualization_summary.json"
    write_json(summary_path, feature_summary(frame, item_stats))
    paths.append(summary_path)
    return paths


def load_feature_frame() -> pd.DataFrame:
    raw = load_processed_data(
        data_root=DEFAULT_CONFIG.data_root,
        agencies=list(DEFAULT_CONFIG.agencies) if DEFAULT_CONFIG.agencies else None,
        max_rows_per_file=DEFAULT_CONFIG.max_rows_per_file,
    )
    frame = prepare_training_frame(
        raw,
        price_kinds=DEFAULT_CONFIG.price_kinds,
        min_unit_price=DEFAULT_CONFIG.min_unit_price,
        max_unit_price=DEFAULT_CONFIG.max_unit_price,
    )
    frame["log10_unit_price"] = np.log10(frame["unit_price"].clip(lower=0.01))
    return frame


def item_description_stats(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("item_description_clean", observed=False)["unit_price"]
    stats = grouped.agg(
        count="size", median="median", mean="mean", std="std", min="min", max="max"
    )
    quantiles = grouped.quantile([0.1, 0.25, 0.75, 0.9]).unstack()
    stats["p10"] = quantiles[0.1]
    stats["q25"] = quantiles[0.25]
    stats["q75"] = quantiles[0.75]
    stats["p90"] = quantiles[0.9]
    stats["iqr"] = stats["q75"] - stats["q25"]
    stats["p90_p10_range"] = stats["p90"] - stats["p10"]
    stats["log10_p90_p10_range"] = np.log10(stats["p90"].clip(lower=0.01)) - np.log10(
        stats["p10"].clip(lower=0.01)
    )
    stats["coefficient_of_variation"] = stats["std"] / stats["mean"].replace(0, np.nan)
    stats = stats.reset_index().sort_values(
        ["log10_p90_p10_range", "count"], ascending=[False, False]
    )
    return stats


def plot_unit_price_distribution_by_unit(frame: pd.DataFrame, output_dir: Path) -> Path:
    top_units = frame["unit_normalized"].value_counts().head(12).index.tolist()
    data = [
        frame.loc[frame["unit_normalized"].eq(unit), "unit_price"]
        .clip(lower=0.01)
        .to_numpy()
        for unit in top_units
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.boxplot(
        data,
        tick_labels=top_units,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#bfdbfe"},
    )
    ax.set_yscale("log")
    ax.set_xlabel("Unit")
    ax.set_ylabel("Unit Price, log scale")
    ax.set_title("Unit-Price Distribution by Unit")
    apply_grid(ax)
    return save_figure(fig, output_dir / "unit_price_distribution_by_unit.png")


def plot_item_family_price_distribution(frame: pd.DataFrame, output_dir: Path) -> Path:
    families = frame["item_family"].value_counts().index.tolist()
    data = [
        frame.loc[frame["item_family"].eq(family), "unit_price"]
        .clip(lower=0.01)
        .to_numpy()
        for family in families
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.boxplot(
        data,
        tick_labels=families,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#ccfbf1"},
    )
    ax.set_yscale("log")
    ax.set_xlabel("Item Family")
    ax.set_ylabel("Unit Price, log scale")
    ax.set_title("Unit-Price Distribution by Item Family")
    ax.tick_params(axis="x", rotation=35)
    apply_grid(ax)
    return save_figure(fig, output_dir / "unit_price_distribution_by_item_family.png")


def plot_item_description_price_variance(stats: pd.DataFrame, output_dir: Path) -> Path:
    top = top_variable_item_descriptions(stats, TOP_N).sort_values(
        "log10_p90_p10_range"
    )
    fig, ax = plt.subplots(figsize=(12, 9))
    labels = top["item_description_clean"].map(lambda value: truncate(value, 46))
    y = np.arange(len(top))
    ax.barh(y, top["log10_p90_p10_range"], color=BAR_COLOR)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Log10 p90-p10 Price Spread")
    ax.set_title(
        f"Most Variable Item Descriptions, min {MIN_ITEM_DESCRIPTION_ROWS} rows"
    )
    for index, count in enumerate(top["count"]):
        ax.text(
            top["log10_p90_p10_range"].iloc[index],
            index,
            f"  n={int(count):,}",
            va="center",
            fontsize=8,
        )
    apply_grid(ax)
    return save_figure(fig, output_dir / "item_description_price_variance.png")


def plot_item_description_price_spread(stats: pd.DataFrame, output_dir: Path) -> Path:
    top = top_variable_item_descriptions(stats, 18).sort_values("median")
    labels = top["item_description_clean"].map(lambda value: truncate(value, 42))
    y = np.arange(len(top))
    low = top["p10"].clip(lower=0.01).to_numpy()
    median = top["median"].clip(lower=0.01).to_numpy()
    high = top["p90"].clip(lower=0.01).to_numpy()
    xerr = np.vstack([median - low, high - median])

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.errorbar(
        median, y, xerr=xerr, fmt="o", color=ACCENT_COLOR, ecolor=BAR_COLOR, capsize=3
    )
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Unit Price p10 to p90, log scale")
    ax.set_title("Price Spread for High-Variance Item Descriptions")
    apply_grid(ax)
    return save_figure(fig, output_dir / "item_description_price_spread.png")


def plot_quantity_vs_unit_price_by_family(
    frame: pd.DataFrame, output_dir: Path
) -> Path:
    plot_frame = sample_for_scatter(frame)
    families = sorted(plot_frame["item_family"].dropna().unique())
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(families), 1)))
    color_map = dict(zip(families, colors, strict=False))

    fig, ax = plt.subplots(figsize=(11, 7))
    for family in families:
        subset = plot_frame[plot_frame["item_family"].eq(family)]
        ax.scatter(
            subset["quantity"].clip(lower=0.001),
            subset["unit_price"].clip(lower=0.01),
            s=8,
            alpha=0.25,
            color=color_map[family],
            label=family,
            edgecolors="none",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Quantity, log scale")
    ax.set_ylabel("Unit Price, log scale")
    ax.set_title("Quantity vs Unit Price by Item Family")
    ax.legend(loc="upper right", ncols=2, fontsize=8)
    apply_grid(ax)
    return save_figure(fig, output_dir / "quantity_vs_unit_price_by_family.png")


def plot_price_by_quantity_bucket(frame: pd.DataFrame, output_dir: Path) -> Path:
    summary = (
        frame.groupby("quantity_bucket", observed=False)["unit_price"]
        .agg(count="size", median="median")
        .reset_index()
    )
    p90 = frame.groupby("quantity_bucket", observed=False)["unit_price"].quantile(0.9)
    summary["p90"] = summary["quantity_bucket"].map(p90)
    labels = summary["quantity_bucket"].astype("string").tolist()
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, summary["median"], width, label="Median", color=BAR_COLOR)
    ax.bar(x + width / 2, summary["p90"], width, label="p90", color=ACCENT_COLOR)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_xlabel("Quantity Bucket")
    ax.set_ylabel("Unit Price, log scale")
    ax.set_title("Unit Price by Quantity Bucket")
    ax.legend()
    apply_grid(ax)
    return save_figure(fig, output_dir / "unit_price_by_quantity_bucket.png")


def plot_agency_unit_price_heatmap(frame: pd.DataFrame, output_dir: Path) -> Path:
    top_units = frame["unit_normalized"].value_counts().head(10).index.tolist()
    subset = frame[frame["unit_normalized"].isin(top_units)]
    pivot = subset.pivot_table(
        values="unit_price",
        index="source_agency",
        columns="unit_normalized",
        aggfunc="median",
        observed=False,
    )
    pivot = pivot.reindex(columns=top_units)
    values = np.log10(pivot.astype("float64").clip(lower=0.01))

    fig, ax = plt.subplots(figsize=(11, 5))
    image = ax.imshow(values, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(values.columns)))
    ax.set_xticklabels(values.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(values.index)))
    ax.set_yticklabels(values.index)
    ax.set_title("Median Unit Price by Agency and Unit, log10 scale")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("log10 median unit price")
    return save_figure(fig, output_dir / "agency_unit_median_price_heatmap.png")


def plot_feature_missingness(frame: pd.DataFrame, output_dir: Path) -> Path:
    columns = [
        "source_agency",
        "source_state",
        "district",
        "region",
        "county",
        "agency_item_code",
        "item_description_clean",
        "project_description_clean",
        "unit_normalized",
        "quantity",
    ]
    rates = []
    for column in columns:
        values = frame[column]
        if column in CATEGORICAL_FEATURES:
            missing = values.astype("string").isin(["UNKNOWN", ""])
        else:
            missing = values.isna()
        rates.append(
            {"feature": column, "missing_or_unknown_rate": float(missing.mean())}
        )
    summary = pd.DataFrame(rates).sort_values("missing_or_unknown_rate")

    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(summary))
    ax.barh(y, summary["missing_or_unknown_rate"] * 100, color=ALT_BAR_COLOR)
    ax.set_yticks(y)
    ax.set_yticklabels(summary["feature"])
    ax.set_xlabel("Missing or UNKNOWN (%)")
    ax.set_title("Feature Missingness / UNKNOWN Rate")
    apply_grid(ax)
    return save_figure(fig, output_dir / "feature_missingness.png")


def plot_item_support_vs_variance(stats: pd.DataFrame, output_dir: Path) -> Path:
    plot_stats = stats[stats["count"].ge(5)].copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        plot_stats["count"],
        plot_stats["log10_p90_p10_range"],
        s=14,
        alpha=0.35,
        color=BAR_COLOR,
        edgecolors="none",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Rows per Item Description, log scale")
    ax.set_ylabel("Log10 p90-p10 Price Spread")
    ax.set_title("Item Description Support vs Price Variance")
    apply_grid(ax)
    return save_figure(fig, output_dir / "item_description_support_vs_variance.png")


def plot_top_item_descriptions(frame: pd.DataFrame, output_dir: Path) -> Path:
    counts = frame["item_description_clean"].value_counts().head(20)
    medians = frame.groupby("item_description_clean", observed=False)[
        "unit_price"
    ].median()
    summary = pd.DataFrame(
        {
            "description": counts.index,
            "count": counts.values,
            "median": [medians.loc[description] for description in counts.index],
        }
    ).sort_values("count")

    fig, ax1 = plt.subplots(figsize=(12, 8))
    y = np.arange(len(summary))
    ax1.barh(y, summary["count"], color=BAR_COLOR)
    ax1.set_yticks(y)
    ax1.set_yticklabels(summary["description"].map(lambda value: truncate(value, 45)))
    ax1.set_xlabel("Row Count")
    ax1.set_title("Most Common Item Descriptions")
    ax2 = ax1.twiny()
    ax2.scatter(summary["median"], y, color=ACCENT_COLOR, label="Median price")
    ax2.set_xscale("log")
    ax2.set_xlabel("Median Unit Price, log scale")
    apply_grid(ax1)
    return save_figure(fig, output_dir / "top_item_descriptions.png")


def top_variable_item_descriptions(stats: pd.DataFrame, rows: int) -> pd.DataFrame:
    return (
        stats[stats["count"].ge(MIN_ITEM_DESCRIPTION_ROWS)]
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["log10_p90_p10_range", "p10", "p90", "median"])
        .head(rows)
        .copy()
    )


def feature_summary(frame: pd.DataFrame, item_stats: pd.DataFrame) -> dict[str, Any]:
    top_variable = top_variable_item_descriptions(item_stats, 10)
    return {
        "rows": int(len(frame)),
        "date_min": str(frame["effective_date"].min().date()),
        "date_max": str(frame["effective_date"].max().date()),
        "unit_price": {
            "median": float(frame["unit_price"].median()),
            "mean": float(frame["unit_price"].mean()),
            "p90": float(frame["unit_price"].quantile(0.9)),
            "p99": float(frame["unit_price"].quantile(0.99)),
        },
        "top_units": frame["unit_normalized"].value_counts().head(15).to_dict(),
        "item_families": frame["item_family"].value_counts().to_dict(),
        "top_variable_item_descriptions": top_variable[
            [
                "item_description_clean",
                "count",
                "median",
                "p10",
                "p90",
                "log10_p90_p10_range",
            ]
        ].to_dict(orient="records"),
        "model_feature_count": len(MODEL_FEATURES),
        "numeric_feature_count": len(NUMERIC_FEATURES),
        "categorical_feature_count": len(CATEGORICAL_FEATURES),
    }


def sample_for_scatter(frame: pd.DataFrame) -> pd.DataFrame:
    if len(frame) <= SCATTER_SAMPLE_SIZE:
        return frame
    return frame.sample(SCATTER_SAMPLE_SIZE, random_state=DEFAULT_CONFIG.random_state)


def truncate(value: Any, max_length: int) -> str:
    text = str(value)
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def apply_grid(ax) -> None:
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8, alpha=0.75)
    ax.set_axisbelow(True)


def save_figure(fig, output_path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
