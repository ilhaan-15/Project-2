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