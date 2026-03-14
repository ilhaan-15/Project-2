#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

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


class NearestNeighborEvaluator:
    def __init__(self, labels: Sequence[float], rows: Sequence[Sequence[float]]) -> None:
        self.labels = list(labels)
        self.rows = [list(row) for row in rows]
        self.instance_count = len(self.rows)
        self.feature_count = len(self.rows[0])
        self._cache: Dict[Tuple[int, ...], float] = {}
        self._np_data = np.array(self.rows, dtype=np.float64)
        self._np_labels = np.array(self.labels, dtype=np.float64)

    def accuracy_for(self, features: Sequence[int]) -> float:
        key = tuple(sorted(features))
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        if not features:
            accuracy = majority_label_accuracy(self.labels)
            self._cache[key] = accuracy
            return accuracy

        col_indices = [f - 1 for f in features]
        data = self._np_data[:, col_indices]
        labels = self._np_labels
        n = self.instance_count
        correct = 0

        for i in range(n):
            diff = data - data[i]
            dists = np.einsum("ij,ij->i", diff, diff)
            dists[i] = np.inf
            nearest = np.argmin(dists)
            if labels[nearest] == labels[i]:
                correct += 1

        accuracy = correct / n
        self._cache[key] = accuracy
        return accuracy

def print_dataset_summary(evaluator: NearestNeighborEvaluator) -> None:
    print(
        f"This dataset has {evaluator.feature_count} features "
        f"(not including the class attribute), with {evaluator.instance_count} instances.\n"
    )


def run_forward_selection(
    evaluator: NearestNeighborEvaluator,
    trace: str = "full",
) -> Tuple[List[int], float, List[Tuple[List[int], float]]]:
    all_features = list(range(1, evaluator.feature_count + 1))
    all_features_accuracy = evaluator.accuracy_for(all_features)

    print(
        "Running nearest neighbor with all "
        f"{evaluator.feature_count} features, using \"leaving-one-out\" evaluation, "
        f"I get an accuracy of {format_accuracy_percent(all_features_accuracy)}\n"
    )
    print("Beginning search.\n")

    current_features: List[int] = []
    best_overall_features: List[int] = []
    best_overall_accuracy = 0.0
    history: List[Tuple[List[int], float]] = []
    trace_candidates = trace == "full"

    for _level in range(evaluator.feature_count):
        best_level_feature = None
        best_level_features: List[int] = []
        best_level_accuracy = -1.0

        for candidate in all_features:
            if candidate in current_features:
                continue

            candidate_features = current_features + [candidate]
            candidate_accuracy = evaluator.accuracy_for(candidate_features)
            if trace_candidates:
                print(
                    f"   Using feature(s) {format_feature_set(candidate_features)} "
                    f"accuracy is {format_accuracy_percent(candidate_accuracy)}"
                )

            if candidate_accuracy > best_level_accuracy:
                best_level_accuracy = candidate_accuracy
                best_level_feature = candidate
                best_level_features = candidate_features

        current_features = best_level_features
        history.append((current_features[:], best_level_accuracy))

        if best_level_accuracy > best_overall_accuracy:
            best_overall_accuracy = best_level_accuracy
            best_overall_features = current_features[:]
        else:
            print("\n(Warning, Accuracy has decreased! Continuing search in case of local maxima)")

        print(
            f"Feature set {format_feature_set(current_features)} was best, "
            f"accuracy is {format_accuracy_percent(best_level_accuracy)}\n"
        )

    print(
        "Finished search!! The best feature subset is "
        f"{format_feature_set(best_overall_features)}, which has an accuracy of "
        f"{format_accuracy_percent(best_overall_accuracy)}"
    )

    return best_overall_features, best_overall_accuracy, history


def run_backward_elimination(
    evaluator: NearestNeighborEvaluator,
    trace: str = "full",
) -> Tuple[List[int], float, List[Tuple[List[int], float]]]:
    current_features = list(range(1, evaluator.feature_count + 1))
    starting_accuracy = evaluator.accuracy_for(current_features)

    print(
        "Running nearest neighbor with all "
        f"{evaluator.feature_count} features, using \"leaving-one-out\" evaluation, "
        f"I get an accuracy of {format_accuracy_percent(starting_accuracy)}\n"
    )
    print("Beginning search.\n")

    best_overall_features = current_features[:]
    best_overall_accuracy = starting_accuracy
    history: List[Tuple[List[int], float]] = [(current_features[:], starting_accuracy)]
    trace_candidates = trace == "full"

    while len(current_features) > 1:
        best_level_features: List[int] = []
        best_level_accuracy = -1.0

        for candidate in current_features:
            candidate_features = [feature for feature in current_features if feature != candidate]
            candidate_accuracy = evaluator.accuracy_for(candidate_features)
            if trace_candidates:
                print(
                    f"   Using feature(s) {format_feature_set(candidate_features)} "
                    f"accuracy is {format_accuracy_percent(candidate_accuracy)}"
                )

            if candidate_accuracy > best_level_accuracy:
                best_level_accuracy = candidate_accuracy
                best_level_features = candidate_features

        current_features = best_level_features
        history.append((current_features[:], best_level_accuracy))

        if best_level_accuracy > best_overall_accuracy:
            best_overall_accuracy = best_level_accuracy
            best_overall_features = current_features[:]
        else:
            print("\n(Warning, Accuracy has decreased! Continuing search in case of local maxima)")

        print(
            f"Feature set {format_feature_set(current_features)} was best, "
            f"accuracy is {format_accuracy_percent(best_level_accuracy)}\n"
        )

    print(
        "Finished search!! The best feature subset is "
        f"{format_feature_set(best_overall_features)}, which has an accuracy of "
        f"{format_accuracy_percent(best_overall_accuracy)}"
    )

    return best_overall_features, best_overall_accuracy, history

def evaluate_specific_subset(path: str | Path, features: Iterable[int]) -> float:
    labels, rows = load_space_delimited_dataset(path)
    evaluator = NearestNeighborEvaluator(labels, rows)
    return evaluator.accuracy_for(list(features))


def interactive_main() -> None:
    print("Welcome to Bertie Woosters Feature Selection Algorithm.")
    filename = input("Type in the name of the file to test: ").strip()
    print("\nType the number of the algorithm you want to run.\n")
    print("   1)   Forward Selection")
    print("   2)   Backward Elimination\n")
    selection = input().strip()

    labels, rows = load_space_delimited_dataset(filename)
    evaluator = NearestNeighborEvaluator(labels, rows)

    print()
    print_dataset_summary(evaluator)

    if selection == "1":
        run_forward_selection(evaluator)
    elif selection == "2":
        run_backward_elimination(evaluator)
    else:
        raise SystemExit(f"unknown selection: {selection}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Feature selection with 1-NN and leave-one-out validation.")
    parser.add_argument("--file", help="Dataset file to load.")
    parser.add_argument(
        "--algorithm",
        choices=["forward", "backward"],
        help="Search algorithm to run. Omit to use interactive mode.",
    )
    parser.add_argument(
        "--trace",
        choices=["full", "level"],
        default="full",
        help="Trace output verbosity. 'full' prints every candidate; 'level' prints only per-level best + final.",
    )
    parser.add_argument(
        "--evaluate",
        nargs="+",
        type=int,
        help="Evaluate a specific 1-based feature subset and print raw accuracy.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.file and args.evaluate:
        accuracy = evaluate_specific_subset(args.file, args.evaluate)
        print(f"{accuracy:.6f}")
        return

    if args.file and args.algorithm:
        labels, rows = load_space_delimited_dataset(args.file)
        evaluator = NearestNeighborEvaluator(labels, rows)
        print_dataset_summary(evaluator)

        if args.algorithm == "forward":
            run_forward_selection(evaluator, trace=args.trace)
        else:
            run_backward_elimination(evaluator, trace=args.trace)
        return

    interactive_main()

if __name__ == "__main__":
    main()
