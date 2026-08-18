from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prediction.features import (
    chronological_train_test_split,
    composite_key,
    load_processed_data,
    prepare_training_frame,
)
from prediction.test_unit_price_model import (
    METADATA_PATH,
    MODEL_PATH,
    config_from_metadata,
    load_metadata,
)
from prediction.evaluation import PRICE_BUCKET_LABELS, unit_price_buckets
from prediction.training_config import DEFAULT_CONFIG


VISUALIZATION_DIR = Path("prediction/artifacts/visualizations")
TOP_ERROR_ROWS = 25
SCATTER_SAMPLE_SIZE = 50_000
BAR_COLOR = "#3b82f6"
ALT_BAR_COLOR = "#14b8a6"
ACCENT_COLOR = "#f97316"
GRID_COLOR = "#d8dee9"


def main() -> None:
    paths = generate_visualizations()
    print(json.dumps({"visualizations": [str(path) for path in paths]}, indent=2))


def generate_visualizations(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    output_dir: Path = VISUALIZATION_DIR,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics, summary = build_prediction_diagnostics(model_path, metadata_path)

    paths = [
        plot_actual_vs_predicted(diagnostics, output_dir),
        plot_error_by_price_bucket(diagnostics, output_dir),
        plot_error_by_unit(diagnostics, output_dir),
        plot_error_by_item_family(diagnostics, output_dir),
        plot_seen_vs_unseen(diagnostics, output_dir),
        plot_residual_vs_quantity(diagnostics, output_dir),
        plot_error_by_agency(diagnostics, output_dir),
    ]

    top_errors_csv = output_dir / "top_absolute_errors.csv"
    top_errors_png = output_dir / "top_absolute_errors.png"
    top_errors = top_absolute_errors(diagnostics, TOP_ERROR_ROWS)
    top_errors.to_csv(top_errors_csv, index=False)
    save_top_errors_table(top_errors, top_errors_png)
    paths.extend([top_errors_png, top_errors_csv])

    summary_path = output_dir / "visualization_summary.json"
    write_json(summary_path, summary)
    paths.append(summary_path)
    return paths


def build_prediction_diagnostics(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}. Train the model first."
        )

    metadata = load_metadata(metadata_path)
    config = config_from_metadata(metadata, metadata_path.parent)
    model = joblib.load(model_path)

    raw = load_processed_data(
        data_root=config.data_root,
        agencies=list(config.agencies) if config.agencies else None,
        max_rows_per_file=config.max_rows_per_file,
    )
    prepared = prepare_training_frame(
        raw,
        price_kinds=config.price_kinds,
        min_unit_price=config.min_unit_price,
        max_unit_price=config.max_unit_price,
    )
    train, test = chronological_train_test_split(
        prepared,
        test_fraction=config.test_fraction,
        cutoff_date=config.test_cutoff_date,
    )

    predictions = np.maximum(model.predict(test), 0.0)
    actual = test["unit_price"].astype("float64").to_numpy()
    absolute_error = np.abs(actual - predictions)
    signed_error = predictions - actual

    diagnostics = test[
        [
            "effective_date",
            "source_agency",
            "source_state",
            "district",
            "region",
            "county",
            "agency_item_code",
            "item_description_clean",
            "project_description_clean",
            "item_family",
            "project_family",
            "quantity",
            "quantity_bucket",
            "unit_normalized",
            "is_lump_sum_or_mobilization",
        ]
    ].copy()
    diagnostics["actual_unit_price"] = actual
    diagnostics["predicted_unit_price"] = predictions
    diagnostics["signed_error"] = signed_error
    diagnostics["absolute_error"] = absolute_error
    diagnostics["price_bucket"] = pd.Categorical(
        unit_price_buckets(actual),
        categories=PRICE_BUCKET_LABELS,
        ordered=True,
    )
    diagnostics.attrs["metric_price_floor"] = config.metric_price_floor
    diagnostics["seen_item_unit"] = seen_group(
        train,
        test,
        ["source_agency", "agency_item_code", "unit_normalized"],
    )
    diagnostics["seen_quantity_item_unit"] = seen_group(
        train,
        test,
        ["source_agency", "agency_item_code", "unit_normalized", "quantity_bucket"],
    )

    summary = {
        "rows": int(len(diagnostics)),
        "model_path": str(model_path),
        "test_date_min": str(diagnostics["effective_date"].min().date()),
        "test_date_max": str(diagnostics["effective_date"].max().date()),
        "global": metric_summary(diagnostics),
        "by_price_bucket": group_summary(diagnostics, "price_bucket").to_dict(
            orient="records"
        ),
        "by_seen_item_unit": group_summary(diagnostics, "seen_item_unit").to_dict(
            orient="records"
        ),
        "by_unit_top_support": (
            group_summary(diagnostics, "unit_normalized")
            .sort_values(["count", "mae"], ascending=[False, False])
            .head(20)
            .to_dict(orient="records")
        ),
    }
    return diagnostics, summary


def seen_group(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str]
) -> np.ndarray:
    train_keys = set(composite_key(train, columns))
    test_keys = composite_key(test, columns)
    return np.where(test_keys.isin(train_keys), "seen", "unseen")


def metric_summary(
    frame: pd.DataFrame, metric_price_floor: float | None = None
) -> dict[str, float | int]:
    actual = frame["actual_unit_price"].astype("float64").to_numpy()
    predicted = frame["predicted_unit_price"].astype("float64").to_numpy()
    absolute_error = np.abs(actual - predicted)
    floored_ape = floored_absolute_percentage_error(
        actual,
        predicted,
        metric_price_floor_for(frame, metric_price_floor),
    )
    return {
        "count": int(len(frame)),
        "mae": float(np.mean(absolute_error)) if len(absolute_error) else 0.0,
        "rmse": float(np.sqrt(np.mean(np.square(absolute_error))))
        if len(absolute_error)
        else 0.0,
        "floored_p50_absolute_percentage_error": (
            float(np.quantile(floored_ape, 0.5)) if len(floored_ape) else 0.0
        ),
        "floored_p90_absolute_percentage_error": (
            float(np.quantile(floored_ape, 0.9)) if len(floored_ape) else 0.0
        ),
        "floored_within_25_percent_accuracy": (
            float(np.mean(floored_ape <= 0.25)) if len(floored_ape) else 0.0
        ),
        "r2": safe_r2(actual, predicted),
    }


def group_summary(
    frame: pd.DataFrame,
    column: str,
    metric_price_floor: float | None = None,
) -> pd.DataFrame:
    floor = metric_price_floor_for(frame, metric_price_floor)
    rows = []
    for group, group_frame in frame.groupby(column, observed=False):
        row = metric_summary(group_frame, floor)
        row["group"] = group
        rows.append(row)
    return pd.DataFrame(rows)


def metric_price_floor_for(frame: pd.DataFrame, value: float | None = None) -> float:
    if value is not None:
        return float(value)
    return float(
        frame.attrs.get("metric_price_floor", DEFAULT_CONFIG.metric_price_floor)
    )


def floored_absolute_percentage_error(
    actual: np.ndarray,
    predicted: np.ndarray,
    metric_price_floor: float,
) -> np.ndarray:
    nonzero = actual > 0
    floored = nonzero & (actual >= metric_price_floor)
    if not np.any(floored):
        return np.array([], dtype="float64")
    return np.abs((actual[floored] - predicted[floored]) / actual[floored])


def safe_r2(actual: np.ndarray, predicted: np.ndarray) -> float:
    if len(actual) < 2:
        return 0.0
    residual_sum_of_squares = float(np.sum(np.square(actual - predicted)))
    total_sum_of_squares = float(np.sum(np.square(actual - np.mean(actual))))
    if total_sum_of_squares == 0.0:
        return 1.0 if residual_sum_of_squares == 0.0 else 0.0
    return float(1.0 - (residual_sum_of_squares / total_sum_of_squares))


def plot_actual_vs_predicted(frame: pd.DataFrame, output_dir: Path) -> Path:
    plot_frame = sample_for_scatter(frame)
    fig, ax = plt.subplots(figsize=(9, 7))
    normal = plot_frame["is_lump_sum_or_mobilization"].astype("float64") < 0.5
    ax.scatter(
        plot_frame.loc[normal, "actual_unit_price"].clip(lower=0.01),
        plot_frame.loc[normal, "predicted_unit_price"].clip(lower=0.01),
        s=8,
        alpha=0.25,
        color=BAR_COLOR,
        label="Other items",
        edgecolors="none",
    )
    ax.scatter(
        plot_frame.loc[~normal, "actual_unit_price"].clip(lower=0.01),
        plot_frame.loc[~normal, "predicted_unit_price"].clip(lower=0.01),
        s=12,
        alpha=0.35,
        color=ACCENT_COLOR,
        label="LS / mobilization",
        edgecolors="none",
    )
    bounds = [
        max(
            0.01,
            min(
                plot_frame["actual_unit_price"].min(),
                plot_frame["predicted_unit_price"].min(),
            ),
        ),
        max(
            plot_frame["actual_unit_price"].max(),
            plot_frame["predicted_unit_price"].max(),
        ),
    ]
    ax.plot(bounds, bounds, color="#111827", linewidth=1.4, label="Perfect prediction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual Unit Price, log scale")
    ax.set_ylabel("Predicted Unit Price, log scale")
    ax.set_title("Actual vs Predicted Unit Price")
    ax.legend(loc="upper left")
    apply_grid(ax)
    return save_figure(fig, output_dir / "actual_vs_predicted_log.png")


def plot_error_by_price_bucket(frame: pd.DataFrame, output_dir: Path) -> Path:
    summary = group_summary(frame, "price_bucket")
    labels = summary["group"].astype("string").tolist()
    x = np.arange(len(labels))
    width = 0.38

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].bar(x - width / 2, summary["mae"], width, label="MAE", color=BAR_COLOR)
    axes[0].bar(
        x + width / 2,
        summary["rmse"],
        width,
        label="RMSE",
        color=ALT_BAR_COLOR,
    )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Dollar Error, log scale")
    axes[0].set_title("Error by Unit-Price Bucket")
    axes[0].legend()
    apply_grid(axes[0])

    axes[1].bar(
        x, summary["floored_within_25_percent_accuracy"] * 100, color=ACCENT_COLOR
    )
    axes[1].set_ylabel("Floored Within 25%")
    axes[1].set_xlabel("Actual Unit-Price Bucket")
    axes[1].set_ylim(0, 100)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=35, ha="right")
    apply_grid(axes[1])
    return save_figure(fig, output_dir / "error_by_price_bucket.png")


def plot_error_by_unit(frame: pd.DataFrame, output_dir: Path) -> Path:
    summary = group_summary(frame, "unit_normalized")
    summary = (
        summary[summary["count"].ge(100)].sort_values("mae", ascending=False).head(15)
    )
    return horizontal_metric_plot(
        summary,
        output_dir / "error_by_unit.png",
        "Highest MAE by Unit",
        "MAE",
    )


def plot_error_by_item_family(frame: pd.DataFrame, output_dir: Path) -> Path:
    summary = group_summary(frame, "item_family").sort_values("mae", ascending=True)
    return horizontal_metric_plot(
        summary,
        output_dir / "error_by_item_family.png",
        "MAE by Item Family",
        "MAE",
    )


def plot_seen_vs_unseen(frame: pd.DataFrame, output_dir: Path) -> Path:
    item_summary = group_summary(frame, "seen_item_unit")
    qty_summary = group_summary(frame, "seen_quantity_item_unit")
    item_summary["group"] = "item/unit " + item_summary["group"].astype("string")
    qty_summary["group"] = "qty item/unit " + qty_summary["group"].astype("string")
    summary = pd.concat([item_summary, qty_summary], ignore_index=True)
    summary = summary.sort_values("group")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(summary))
    axes[0].bar(x, summary["mae"], color=BAR_COLOR)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary["group"], rotation=25, ha="right")
    axes[0].set_ylabel("MAE")
    axes[0].set_title("MAE for Seen vs Unseen Items")
    apply_grid(axes[0])

    axes[1].bar(
        x, summary["floored_within_25_percent_accuracy"] * 100, color=ACCENT_COLOR
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(summary["group"], rotation=25, ha="right")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Floored Within 25%")
    axes[1].set_title("Floored Tolerance Accuracy for Seen vs Unseen Items")
    apply_grid(axes[1])
    return save_figure(fig, output_dir / "seen_vs_unseen_item_unit.png")


def plot_residual_vs_quantity(frame: pd.DataFrame, output_dir: Path) -> Path:
    plot_frame = sample_for_scatter(frame)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = np.where(
        plot_frame["is_lump_sum_or_mobilization"].astype("float64").ge(0.5),
        ACCENT_COLOR,
        BAR_COLOR,
    )
    ax.scatter(
        plot_frame["quantity"].clip(lower=0.001),
        plot_frame["signed_error"],
        s=8,
        alpha=0.28,
        color=colors,
        edgecolors="none",
    )
    ax.axhline(0, color="#111827", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=100)
    ax.set_xlabel("Quantity, log scale")
    ax.set_ylabel("Predicted - Actual, symlog scale")
    ax.set_title("Residuals vs Quantity")
    apply_grid(ax)
    return save_figure(fig, output_dir / "residual_vs_quantity.png")


def plot_error_by_agency(frame: pd.DataFrame, output_dir: Path) -> Path:
    summary = group_summary(frame, "source_agency").sort_values("mae", ascending=True)
    return horizontal_metric_plot(
        summary,
        output_dir / "error_by_agency.png",
        "MAE by Source Agency",
        "MAE",
    )


def horizontal_metric_plot(
    summary: pd.DataFrame, output_path: Path, title: str, x_label: str
) -> Path:
    fig, ax = plt.subplots(figsize=(10, max(4, len(summary) * 0.42)))
    labels = summary["group"].astype("string").tolist()
    y = np.arange(len(labels))
    ax.barh(y, summary["mae"], color=BAR_COLOR)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(x_label)
    ax.set_title(title)
    for index, (mae, count) in enumerate(
        zip(summary["mae"], summary["count"], strict=False)
    ):
        ax.text(mae, index, f"  n={int(count):,}", va="center", fontsize=8)
    apply_grid(ax)
    return save_figure(fig, output_path)


def top_absolute_errors(frame: pd.DataFrame, rows: int) -> pd.DataFrame:
    columns = [
        "effective_date",
        "source_agency",
        "district",
        "agency_item_code",
        "item_description_clean",
        "quantity",
        "unit_normalized",
        "actual_unit_price",
        "predicted_unit_price",
        "absolute_error",
        "price_bucket",
        "seen_item_unit",
    ]
    top = (
        frame.sort_values("absolute_error", ascending=False).head(rows)[columns].copy()
    )
    top["effective_date"] = top["effective_date"].dt.date.astype("string")
    return top


def save_top_errors_table(top_errors: pd.DataFrame, output_path: Path) -> Path:
    display = top_errors[
        [
            "source_agency",
            "district",
            "agency_item_code",
            "item_description_clean",
            "quantity",
            "unit_normalized",
            "actual_unit_price",
            "predicted_unit_price",
            "absolute_error",
        ]
    ].copy()
    display["item_description_clean"] = display["item_description_clean"].map(
        lambda value: truncate(value, 34)
    )
    for column in ("actual_unit_price", "predicted_unit_price", "absolute_error"):
        display[column] = display[column].map(lambda value: f"{value:,.0f}")
    display["quantity"] = display["quantity"].map(lambda value: f"{value:,.2g}")

    fig, ax = plt.subplots(figsize=(18, 0.48 * len(display) + 1.4))
    ax.axis("off")
    table = ax.table(
        cellText=display.values,
        colLabels=[
            "Agency",
            "District",
            "Item Code",
            "Description",
            "Qty",
            "Unit",
            "Actual",
            "Predicted",
            "Abs Error",
        ],
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.3)
    for (row, _column), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#e5e7eb")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#f8fafc")
    ax.set_title(
        "Top Absolute Unit-Price Errors", loc="left", fontsize=14, weight="bold"
    )
    return save_figure(fig, output_path)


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
