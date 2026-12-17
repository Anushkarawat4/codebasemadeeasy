
import json
import unittest
from pathlib import Path

from parser.repository_parser import analyze_repository
from graph.build_graph import build_graph


REPOSITORY_PATH = Path("test_repos/CodeAnalyzerTest")


class TestStaticMetricsIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        results, module_map = analyze_repository(str(REPOSITORY_PATH))
        cls.graph = build_graph(results, module_map)

    def test_six_file_nodes_exist(self):
        files = [
            node
            for node, data in self.graph.nodes(data=True)
            if data.get("type") == "file"
        ]
        self.assertEqual(len(files), 6)

    def test_file_nodes_have_radon_metrics(self):
        files = [
            data
            for _, data in self.graph.nodes(data=True)
            if data.get("type") == "file"
        ]

        for data in files:
            self.assertIn("sloc", data)
            self.assertIn("lloc", data)
            self.assertIn("maintainability_index", data)

    def test_functions_have_radon_complexity(self):
        callables = [
            data
            for _, data in self.graph.nodes(data=True)
            if data.get("type") in ("function", "method")
        ]

        self.assertGreater(len(callables), 0)

        for data in callables:
            self.assertIsNotNone(data.get("radon_complexity"))

    def test_relationship_metrics_exist(self):
        for _, data in self.graph.nodes(data=True):
            self.assertIn("fan_in_imports", data)
            self.assertIn("fan_out_imports", data)
            self.assertIn("fan_in_calls", data)
            self.assertIn("fan_out_calls", data)

    def test_user_service_import_dependency(self):
        node = self.graph.nodes["services/user_service.py"]
        self.assertEqual(node["fan_in_imports"], 2)


if __name__ == "__main__":
    unittest.main()
