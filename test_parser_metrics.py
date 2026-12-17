
import tempfile
import unittest
from pathlib import Path

from parser.python_parser import parse_file


class TestParserMetrics(unittest.TestCase):

    def test_function_metrics(self):
        source = """
def calculate(value):
    if value > 0:
        for i in range(value):
            if i > 2:
                return i
    return 0
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "sample.py"
            file_path.write_text(source, encoding="utf-8")

            result = parse_file(str(file_path))

        function = next(
            item for item in result["functions"]
            if item["name"] == "calculate"
        )

        self.assertEqual(function["return_count"], 2)
        self.assertEqual(function["nesting_depth"], 3)
        self.assertEqual(function["parameters"], 1)
        self.assertGreaterEqual(function["complexity"], 1)

    def test_method_metrics(self):
        source = """
class Example:
    def run(self, enabled):
        if enabled:
            return True
        return False
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "sample.py"
            file_path.write_text(source, encoding="utf-8")

            result = parse_file(str(file_path))

        example = next(
            item for item in result["classes"]
            if item["name"] == "Example"
        )
        method = next(
            item for item in example["methods"]
            if item["name"] == "run"
        )

        self.assertEqual(method["return_count"], 2)
        self.assertEqual(method["nesting_depth"], 1)
        self.assertEqual(method["parameters"], 2)

    def test_simple_function_has_zero_nesting(self):
        source = """
def greet(name):
    return name
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "sample.py"
            file_path.write_text(source, encoding="utf-8")

            result = parse_file(str(file_path))

        function = next(
            item for item in result["functions"]
            if item["name"] == "greet"
        )

        self.assertEqual(function["return_count"], 1)
        self.assertEqual(function["nesting_depth"], 0)


if __name__ == "__main__":
    unittest.main()
