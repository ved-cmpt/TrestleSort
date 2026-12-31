"""Synthetic work orders: generation, checks, family split and summaries."""

from trestlesort.data.generate import build_dataset, build_families
from trestlesort.data.quality import QualityError, check_dataset, check_splits
from trestlesort.data.splits import make_splits
from trestlesort.data.write import write_data

__all__ = [
    "QualityError",
    "build_dataset",
    "build_families",
    "check_dataset",
    "check_splits",
    "make_splits",
    "write_data",
]
