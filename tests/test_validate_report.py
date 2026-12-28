import copy
import json
import unittest
from pathlib import Path

from validate_report import validate


class TestReport(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(
            (Path(__file__).resolve().parents[1] / "results/report.json").read_text()
        )

    def test_frozen_report(self):
        validate(self.report)

    def test_missing_and_duplicate(self):
        for kind in ("graph_results", "native_results"):
            with self.subTest(kind=kind):
                report = copy.deepcopy(self.report)
                report[kind].pop()
                with self.assertRaises(ValueError):
                    validate(report)
                report[kind].append(report[kind][0])
                with self.assertRaises(ValueError):
                    validate(report)

    def test_failed_native(self):
        for status in ("numerical_mismatch", "unsupported_or_error"):
            self.report["native_results"][0]["ort_native_status"] = status
            with self.assertRaises(ValueError):
                validate(self.report)

    def test_bad_number_and_inconsistent_summary(self):
        for bad in (float("nan"), float("inf"), -1, 1, None, True):
            report = copy.deepcopy(self.report)
            report["graph_results"][0]["max_output_abs_error"] = bad
            with self.assertRaises(ValueError):
                validate(report)
        self.report["graph_max_abs_output_error"] = 0
        with self.assertRaises(ValueError):
            validate(self.report)
