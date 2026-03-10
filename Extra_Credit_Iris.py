#!/usr/bin/env python3

from __future__ import annotations

import csv
import io
import math
import statistics
from contextlib import redirect_stdout
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from feature_selection import (
    NearestNeighborEvaluator,
    load_space_delimited_dataset,
    run_forward_selection,
)

ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "iris.data"
RAW_NAMES = ROOT / "iris.names"
NORMALIZED_DATA = ROOT / "extra_credit_iris_normalized.txt"
FEATURE_MAP = ROOT / "extra_credit_iris_feature_map.txt"
TRACE_OUTPUT = ROOT / "extra_credit_iris_forward_trace.txt"
PLOT_OUTPUT = ROOT / "extra_credit_iris_forward_plot.svg"
REPORT_OUTPUT = ROOT / "extra_credit_iris_report.md"
HISTORY_OUTPUT = ROOT / "extra_credit_iris_history.csv"

FEATURE_NAMES = [
    "sepal length",
    "sepal width",
    "petal length",
    "petal width",
]

CLASS_TO_LABEL = {
    "Iris-setosa": 1,
    "Iris-versicolor": 2,
    "Iris-virginica": 3,
}

def load_raw_iris() -> Tuple[List[int], List[List[float]]]:
    labels: List[int] = []
    rows: List[List[float]] = []

    with RAW_DATA.open("r", encoding="ascii") as handle:
        reader = csv.reader(handle)
        for record in reader:
            if not record:
                continue

            features = [float(value) for value in record[:4]]
            label = CLASS_TO_LABEL[record[4]]
            labels.append(label)
            rows.append(features)

    return labels, rows

def z_normalize(rows: Sequence[Sequence[float]]) -> List[List[float]]:
    column_count = len(rows[0])
    columns = [[row[index] for row in rows] for index in range(column_count)]
    means = [statistics.fmean(column) for column in columns]
    stdevs = [statistics.stdev(column) for column in columns]

    normalized_rows: List[List[float]] = []
    for row in rows:
        normalized_rows.append(
            [
                (value - means[index]) / stdevs[index]
                for index, value in enumerate(row)
            ]
        )

    return normalized_rows


def write_assignment_dataset(labels: Sequence[int], rows: Sequence[Sequence[float]]) -> None:
    with NORMALIZED_DATA.open("w", encoding="ascii") as handle:
        for label, row in zip(labels, rows):
            values = [float(label)] + list(row)
            handle.write("".join(f"{value:16.7e}" for value in values))
            handle.write("\n")


def write_feature_map() -> None:
    with FEATURE_MAP.open("w", encoding="ascii") as handle:
        for index, name in enumerate(FEATURE_NAMES, start=1):
            handle.write(f"{index}: {name}\n")

def feature_name(feature_number: int) -> str:
    return FEATURE_NAMES[feature_number - 1]

