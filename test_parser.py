
import unittest
from pathlib import Path

from parser.python_parser import parse_file


REPOSITORY_PATH = Path("test_repos/CodeAnalyzerTest")


class TestPythonParser(unittest.TestCase):

    def test_parse_main_file(self):
        file_path = REPOSITORY_PATH / "main.py"

        self.assertTrue(
            file_path.exists(),
            f"Test file not found: {file_path.resolve()}"
        )

        result = parse_file(str(file_path))

        # Verify the parser returns all expected sections.
        for key in (
            "imports",
            "functions",
            "classes",
            "calls",
            "inheritance",
        ):
            self.assertIn(key, result)

        # main.py should contain imports and a main function.
        self.assertGreater(len(result["imports"]), 0)

        function_names = [
            item["name"] for item in result["functions"]
        ]
        self.assertIn("main", function_names)


if __name__ == "__main__":
    unittest.main()
