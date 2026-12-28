"""Fail CI on missing, duplicated, non-finite, or failed fixed-case checks."""
import argparse
import json
import math
from pathlib import Path

CASES = {"counterexample", *(f"gqa_{i:02d}" for i in range(12))}
GRAPH_KEYS = {(c, o, b) for c in CASES for o in ("pre", "post")
              for b in ("onnx-reference", "onnxruntime-cpu")}
ABS_LIMIT = 3e-6


def validate(report):
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def finite(value, field, limit=None):
        require(type(value) in (int, float) and math.isfinite(value),
                f"{field}: expected finite number")
        if limit is not None:
            require(0 <= value <= limit, f"{field}: outside [0, {limit}]")

    graphs = report["graph_results"]
    native = report["native_results"]
    keys = [(r["case"], r["order"], r["backend"]) for r in graphs]
    require(len(keys) == len(GRAPH_KEYS) and set(keys) == GRAPH_KEYS,
            "Missing, duplicate, or unexpected graph checks")
    keys = [r["case"] for r in native]
    require(len(keys) == len(CASES) and set(keys) == CASES,
            "Missing, duplicate, or unexpected native checks")
    require(report["cases"] == len(CASES), "Case count mismatch")
    require(report["graph_checks"] == len(GRAPH_KEYS), "Graph count mismatch")
    for field, summary in (
        ("max_output_abs_error", "graph_max_abs_output_error"),
        ("max_probability_abs_error", "graph_max_abs_probability_error"),
    ):
        for row in graphs:
            finite(row[field], f"{row['case']}:{field}", ABS_LIMIT)
        finite(report[summary], summary, ABS_LIMIT)
        require(report[summary] == max(r[field] for r in graphs),
                f"{summary}: inconsistent with individual checks")
    for row in native:
        require(row["ort_native_status"] == "pass",
                f"{row['case']}: {row['ort_native_status']}")
        for field in ("reference_post_abs_error", "ort_native_abs_error"):
            finite(row[field], f"{row['case']}:{field}", ABS_LIMIT)
        finite(row["pre_vs_post_abs_diff"], "pre_vs_post_abs_diff")
        require(row["pre_vs_post_abs_diff"] >= 0, "Negative absolute diff")
    for field, expected in (("counterexample_pre", 0.7239274687),
                            ("counterexample_post", 0.2688095741)):
        finite(report[field], field)
        require(abs(report[field] - expected) <= ABS_LIMIT,
                f"{field}: does not match frozen counterexample")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        validate(json.loads(args.report.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Invalid conformance report: {error}\n")
    print("Conformance report validated: 52 graph and 13 native checks.")


if __name__ == "__main__":
    main()
