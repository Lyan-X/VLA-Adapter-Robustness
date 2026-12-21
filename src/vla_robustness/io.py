"""Portable, strict inputs and verification for released results."""
import csv
import json
import math
from pathlib import Path


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check_reference(actual, reference):
    if len(actual) != len(reference):
        raise ValueError("Comparison count differs")
    for got, expected in zip(actual, reference):
        if got["label"] != expected["label"]:
            raise ValueError("Comparison order differs")
        for key, value in expected.items():
            if key in ("first", "second"):
                continue
            other = got.get(key)
            if isinstance(value, (int, float)):
                if other is None or not math.isclose(float(other), float(value), rel_tol=1e-10, abs_tol=1e-9):
                    raise ValueError((got["label"], key, other, value))
            elif isinstance(value, list):
                if not isinstance(other, list) or len(value) != len(other) or any(
                        not math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-9)
                        for a, b in zip(other, value)):
                    raise ValueError((got["label"], key, other, value))
            elif other != value:
                raise ValueError((got["label"], key, other, value))
