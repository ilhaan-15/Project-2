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


def write_history(history: Sequence[Tuple[List[int], float]]) -> None:
    with HISTORY_OUTPUT.open("w", encoding="ascii", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "feature_set", "accuracy", "new_feature", "new_feature_name"])
        previous_set: List[int] = []
        for step, (feature_set, accuracy) in enumerate(history, start=1):
            new_feature = next(feature for feature in feature_set if feature not in previous_set)
            writer.writerow(
                [
                    step,
                    "{" + ",".join(str(feature) for feature in feature_set) + "}",
                    f"{accuracy:.6f}",
                    new_feature,
                    feature_name(new_feature),
                ]
            )
            previous_set = feature_set


def svg_polyline_points(width: int, height: int, accuracies: Sequence[float]) -> str:
    left = 70
    right = width - 40
    top = 30
    bottom = height - 70
    min_accuracy = min(accuracies)
    max_accuracy = max(accuracies)
    span = max(max_accuracy - min_accuracy, 0.02)

    points = []
    for index, accuracy in enumerate(accuracies):
        x = left + index * (right - left) / max(1, len(accuracies) - 1)
        y = bottom - ((accuracy - min_accuracy) / span) * (bottom - top)
        points.append((x, y))

    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)

def point_coordinates(width: int, height: int, accuracies: Sequence[float]) -> List[Tuple[float, float]]:
    left = 70
    right = width - 40
    top = 30
    bottom = height - 70
    min_accuracy = min(accuracies)
    max_accuracy = max(accuracies)
    span = max(max_accuracy - min_accuracy, 0.02)

    points = []
    for index, accuracy in enumerate(accuracies):
        x = left + index * (right - left) / max(1, len(accuracies) - 1)
        y = bottom - ((accuracy - min_accuracy) / span) * (bottom - top)
        points.append((x, y))
    return points


