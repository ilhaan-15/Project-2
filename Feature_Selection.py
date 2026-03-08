#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

Dataset = Tuple[List[float], List[List[float]]]

def load_space_delimited_dataset(path: str | Path) -> Dataset:
    labels: List[float] = []
    rows: List[List[float]] = []

    with open(path, "r", encoding="ascii") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            values = [float(token) for token in line.split()]
            labels.append(values[0])
            rows.append(values[1:])

    if not rows:
        raise ValueError(f"dataset is empty: {path}")

    return labels, rows


def majority_label_accuracy(labels: Sequence[float]) -> float:
    counts = Counter(labels)
    return max(counts.values()) / len(labels)

def format_feature_set(features: Sequence[int]) -> str:
    return "{" + ",".join(str(feature) for feature in features) + "}"

def format_accuracy_percent(accuracy: float) -> str:
    return f"{accuracy * 100:.1f}%"

