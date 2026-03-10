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