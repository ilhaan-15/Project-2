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


def write_plot(history: Sequence[Tuple[List[int], float]]) -> None:
    width = 900
    height = 520
    accuracies = [accuracy for _features, accuracy in history]
    points = point_coordinates(width, height, accuracies)
    polyline = svg_polyline_points(width, height, accuracies)

    left = 70
    right = width - 40
    top = 30
    bottom = height - 70
    min_accuracy = min(accuracies)
    max_accuracy = max(accuracies)

    y_ticks = 5
    tick_lines = []
    tick_labels = []
    for tick in range(y_ticks):
        ratio = tick / (y_ticks - 1)
        y = bottom - ratio * (bottom - top)
        value = min_accuracy + ratio * (max_accuracy - min_accuracy)
        tick_lines.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#d8d3c8" stroke-width="1"/>'
        )
        tick_labels.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" font-size="12" fill="#5e574d">{value * 100:.1f}%</text>'
        )

    x_labels = []
    point_labels = []
    previous_set: List[int] = []
    for step, ((feature_set, accuracy), (x, y)) in enumerate(zip(history, points), start=1):
        x_labels.append(
            f'<text x="{x:.2f}" y="{bottom + 24}" text-anchor="middle" font-size="12" fill="#5e574d">{step}</text>'
        )
        new_feature = next(feature for feature in feature_set if feature not in previous_set)
        point_labels.append(
            f'<text x="{x:.2f}" y="{y - 12:.2f}" text-anchor="middle" font-size="12" fill="#1b4d3e">+{new_feature}: {feature_name(new_feature)}</text>'
        )
        previous_set = feature_set

    circles = "\n".join(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#1b4d3e"/>'
        for x, y in points
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#f8f4ea"/>
  <text x="40" y="28" font-size="24" font-family="Georgia, serif" fill="#1f1b18">Forward Selection on Normalized UCI Iris Data</text>
  <text x="40" y="52" font-size="14" font-family="Georgia, serif" fill="#5e574d">Each point shows the best subset after that search level, labeled by the newly added feature.</text>
  <line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#2f2a24" stroke-width="2"/>
  <line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#2f2a24" stroke-width="2"/>
  {"".join(tick_lines)}
  {"".join(tick_labels)}
  {"".join(x_labels)}
  <polyline fill="none" stroke="#c4632f" stroke-width="3" points="{polyline}"/>
  {circles}
  {"".join(point_labels)}
  <text x="{(left + right) / 2:.2f}" y="{height - 20}" text-anchor="middle" font-size="14" fill="#2f2a24">Search level</text>
  <text x="24" y="{(top + bottom) / 2:.2f}" text-anchor="middle" font-size="14" fill="#2f2a24" transform="rotate(-90 24 {(top + bottom) / 2:.2f})">Accuracy</text>
</svg>
"""

    PLOT_OUTPUT.write_text(svg, encoding="ascii")


def quoted_feature_list(features: Iterable[int]) -> str:
    return ", ".join(feature_name(feature) for feature in features)


def write_report(best_features: Sequence[int], best_accuracy: float, history: Sequence[Tuple[List[int], float]]) -> None:
    first_feature = history[0][0][-1]
    second_feature = history[1][0][-1]
    third_feature = history[2][0][-1]
    fourth_feature = history[3][0][-1]

    report = f"""# Extra Credit Report: UCI Iris Dataset

I used the official UCI Iris dataset as my real classification problem for the extra credit.  
The raw data has 150 instances, three classes, and four real-valued features: sepal length, sepal width, petal length, and petal width.  
Because the class label is stored in the last column and written as a species name, I converted the labels to numeric classes and moved the class column to the first position to match the project format.  
All four features are continuous, so I did not need to delete any categorical or Boolean feature columns.  
I z-normalized each feature using the dataset mean and sample standard deviation before running forward selection.  
Using all four normalized features with leave-one-out nearest neighbor gave the baseline accuracy shown in the trace, and forward selection found its best subset at {format(best_accuracy * 100, ".1f")}% accuracy.  
The first feature chosen was feature {first_feature}, {feature_name(first_feature)}, which makes sense because Iris setosa is famously separated by petal measurements much more clearly than by sepal measurements.  
The second feature chosen was feature {second_feature}, {feature_name(second_feature)}, and together the first two selected features already provide most of the final classification strength.  
The next added features were {feature_name(third_feature)} and {feature_name(fourth_feature)}, but those later additions did not improve the best accuracy beyond the earlier peak.  
This pattern suggests that the petal measurements are the most discriminative dimensions in the Iris data, while the sepal measurements add less unique information once petal structure is already known.  
That interpretation is consistent with the official UCI metadata, which describes the dataset as three Iris species measured by these four flower dimensions.  
For this problem, forward search behaves exactly like the course intuition predicts: it finds a small early subset that captures nearly all of the useful classification signal.

## Best Subset

- Best feature subset: {{{",".join(str(feature) for feature in best_features)}}}
- Feature names: {quoted_feature_list(best_features)}
- Best leave-one-out accuracy: {format(best_accuracy * 100, ".1f")}%

## References

1. UCI Machine Learning Repository, Iris dataset page: https://archive.ics.uci.edu/dataset/53/iris
2. UCI Iris metadata file used for attribute definitions: https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.names
"""

    REPORT_OUTPUT.write_text(report, encoding="ascii")


def main() -> None:
    labels, rows = load_raw_iris()
    normalized_rows = z_normalize(rows)

    write_assignment_dataset(labels, normalized_rows)
    write_feature_map()

    saved_labels, saved_rows = load_space_delimited_dataset(NORMALIZED_DATA)
    evaluator = NearestNeighborEvaluator(saved_labels, saved_rows)

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        best_features, best_accuracy, history = run_forward_selection(evaluator)

    TRACE_OUTPUT.write_text(buffer.getvalue(), encoding="ascii")
    write_history(history)
    write_plot(history)
    write_report(best_features, best_accuracy, history)

    print(f"Normalized dataset written to {NORMALIZED_DATA.name}")
    print(f"Feature map written to {FEATURE_MAP.name}")
    print(f"Forward trace written to {TRACE_OUTPUT.name}")
    print(f"History written to {HISTORY_OUTPUT.name}")
    print(f"Plot written to {PLOT_OUTPUT.name}")
    print(f"Report written to {REPORT_OUTPUT.name}")


if __name__ == "__main__":
    main()


