"""
Question 02 - Excel Runtime Analysis and Charts

This script solves question 2 of Project 3.
It reads the Excel file dynamically, draws bar/line/box charts, appends the
new 700KB row, redraws the charts without changing plotting code, and computes
the mean runtime of Alg.2 for data sizes 100KB to 600KB.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from openpyxl import load_workbook

CURRENT_DIR = Path(__file__).resolve().parent
QUESTION_DIR = CURRENT_DIR.parent
DATA_DIR = QUESTION_DIR / "data"
OUTPUT_DIR = QUESTION_DIR / "outputs"
ORIGINAL_OUTPUT_DIR = OUTPUT_DIR / "original"
UPDATED_OUTPUT_DIR = OUTPUT_DIR / "updated"
for folder in [DATA_DIR, ORIGINAL_OUTPUT_DIR, UPDATED_OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


def read_runtime_excel(excel_path: Path) -> pd.DataFrame:
    """Read runtime data from Excel without entering rows/columns manually."""
    df = pd.read_excel(excel_path, engine="openpyxl", header=0)
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = [str(column).strip() for column in df.columns]

    first_col = df.columns[0]
    df = df[df[first_col].notna()].copy()

    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Data_Size_KB"] = (
        df[first_col]
        .astype(str)
        .str.extract(r"(\d+)")[0]
        .astype(int)
    )
    df = df.sort_values("Data_Size_KB").reset_index(drop=True)
    return df


def get_algorithm_columns(df: pd.DataFrame) -> list[str]:
    """Return all algorithm columns dynamically."""
    first_col = df.columns[0]
    return [column for column in df.columns if column not in {first_col, "Data_Size_KB"}]


def plot_runtime_charts(df: pd.DataFrame, output_dir: Path, label: str) -> dict[str, Path]:
    """Draw bar, line, and box charts from the dataframe."""
    first_col = df.columns[0]
    alg_cols = get_algorithm_columns(df)
    chart_paths: dict[str, Path] = {}

    # Bar chart
    x_pos = np.arange(len(df[first_col]))
    width = 0.8 / len(alg_cols)
    plt.figure(figsize=(9, 5.5))
    for i, col in enumerate(alg_cols):
        plt.bar(x_pos + (i - (len(alg_cols) - 1) / 2) * width, df[col], width=width, label=col)
    plt.xticks(x_pos, df[first_col])
    plt.xlabel("Data size")
    plt.ylabel("Runtime")
    plt.title(f"Question 2 - Runtime Bar Chart ({label})")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    chart_paths["bar"] = output_dir / "q2_bar_chart.png"
    plt.savefig(chart_paths["bar"], dpi=200)
    plt.close()

    # Line chart
    plt.figure(figsize=(9, 5.5))
    for col in alg_cols:
        plt.plot(df[first_col], df[col], marker="o", label=col)
    plt.xlabel("Data size")
    plt.ylabel("Runtime")
    plt.title(f"Question 2 - Runtime Line Chart ({label})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    chart_paths["line"] = output_dir / "q2_line_chart.png"
    plt.savefig(chart_paths["line"], dpi=200)
    plt.close()

    # Box chart
    plt.figure(figsize=(8, 5.5))
    try:
        plt.boxplot([df[col].dropna() for col in alg_cols], tick_labels=alg_cols)
    except TypeError:
        plt.boxplot([df[col].dropna() for col in alg_cols], labels=alg_cols)
    plt.ylabel("Runtime")
    plt.title(f"Question 2 - Runtime Box Chart ({label})")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    chart_paths["box"] = output_dir / "q2_box_chart.png"
    plt.savefig(chart_paths["box"], dpi=200)
    plt.close()

    return chart_paths


def append_runtime_row_if_missing(excel_path: Path, data_size: str, values: list[float]) -> None:
    """Append the requested new row if it does not already exist in the Excel file."""
    workbook = load_workbook(excel_path)
    sheet = workbook.active

    existing_sizes = set()
    last_data_row = 1
    for row_index in range(2, sheet.max_row + 1):
        cell_value = sheet.cell(row=row_index, column=1).value
        if cell_value is not None and str(cell_value).strip() != "":
            existing_sizes.add(str(cell_value).strip())
            last_data_row = row_index

    if data_size not in existing_sizes:
        target_row = last_data_row + 1
        sheet.cell(row=target_row, column=1, value=data_size)
        for column_index, value in enumerate(values, start=2):
            sheet.cell(row=target_row, column=column_index, value=value)

    workbook.save(excel_path)


def calculate_alg2_mean_100_to_600(df: pd.DataFrame) -> float:
    """Calculate mean runtime of Alg.2 for 100KB through 600KB."""
    alg2_col = next(column for column in df.columns if column.strip().lower() == "alg.2")
    filtered = df[(df["Data_Size_KB"] >= 100) & (df["Data_Size_KB"] <= 600)]
    return float(filtered[alg2_col].mean())


def main() -> None:
    source_excel = DATA_DIR / "project3_data.xlsx"
    updated_excel = DATA_DIR / "project3_data_updated.xlsx"

    if not source_excel.exists():
        raise FileNotFoundError(f"Excel file was not found: {source_excel}")

    shutil.copy2(source_excel, updated_excel)

    original_df = read_runtime_excel(source_excel)
    plot_runtime_charts(original_df, ORIGINAL_OUTPUT_DIR, "original data")
    original_df.to_csv(ORIGINAL_OUTPUT_DIR / "q2_original_data.csv", index=False, encoding="utf-8-sig")

    append_runtime_row_if_missing(updated_excel, "700KB", [80, 320, 700])
    updated_df = read_runtime_excel(updated_excel)
    plot_runtime_charts(updated_df, UPDATED_OUTPUT_DIR, "after adding 700KB")
    updated_df.to_csv(UPDATED_OUTPUT_DIR / "q2_updated_data.csv", index=False, encoding="utf-8-sig")

    alg2_mean = calculate_alg2_mean_100_to_600(original_df)
    result_text = []
    result_text.append("Question 2 - Excel Runtime Analysis")
    result_text.append("")
    result_text.append("Original data:")
    result_text.append(original_df.to_string(index=False))
    result_text.append("")
    result_text.append("Updated data after adding 700KB:")
    result_text.append(updated_df.to_string(index=False))
    result_text.append("")
    result_text.append(f"Mean runtime of Alg.2 for 100KB to 600KB = {alg2_mean}")
    result_text.append("")
    result_text.append("Chart files were saved in outputs/original and outputs/updated.")

    output_file = OUTPUT_DIR / "q2_output_summary.txt"
    output_file.write_text("\n".join(result_text), encoding="utf-8")
    print("\n".join(result_text))


if __name__ == "__main__":
    main()
