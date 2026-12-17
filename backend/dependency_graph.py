"""
File-level Dynamic Dependency Graph Builder and Node Feature Extractor.
Constructs G = (V, E, X) for source files, computes exact feature schema,
and supports caching and pair-feature extraction.
"""

import ast
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import networkx as nx

from backend.git_service import (
    DEFAULT_EXCLUDED_DIRS,
    SUPPORTED_EXTENSIONS,
    get_commit_history_for_files,
)
from parser.python_parser import parse_file

# Schema names in fixed training order
FEATURE_NAMES = [
    "fan_in",
    "fan_out",
    "change_frequency",
    "lines_of_code",
    "cyclomatic_complexity",
    "co_change_breadth",
]

PAIR_FEATURE_NAMES = [
    "is_direct_dependency",
    "shortest_path_distance",
    "pair_co_change_frequency",
]


class PythonAstAnalyzer:
    """Extracts file-level imports and external references from Python source code."""

    @staticmethod
    def parse_python_file(file_path: Path) -> Dict[str, any]:
        """Parse Python source file for imports, classes, functions, calls, and LOC."""
        path = Path(file_path)
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return {
                "error": str(exc),
                "loc": 0,
                "imports": [],
                "functions": [],
                "classes": [],
                "calls": [],
                "complexity": 1,
            }

        try:
            parsed = parse_file(str(path))
            # Calculate total complexity as sum of function/method complexities
            total_complexity = 1
            for fn in parsed.get("functions", []):
                total_complexity += fn.get("complexity", 1)
            for cls in parsed.get("classes", []):
                for m in cls.get("methods", []):
                    total_complexity += m.get("complexity", 1)

            parsed["total_complexity"] = total_complexity
            return parsed
        except Exception:
            # Fallback basic AST parse if parse_file encounters a syntax anomaly
            try:
                tree = ast.parse(source)
                lines = len(source.splitlines())
                imports = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for name in node.names:
                            imports.append({"module": name.name, "line": node.lineno})
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imports.append({
                            "module": node.module,
                            "names": [n.name for n in node.names],
                            "level": node.level,
                            "line": node.lineno,
                        })
                return {
                    "loc": lines,
                    "imports": imports,
                    "functions": [],
                    "classes": [],
                    "calls": [],
                    "total_complexity": 1,
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "loc": len(source.splitlines()),
                    "imports": [],
                    "functions": [],
                    "classes": [],
                    "calls": [],
                    "total_complexity": 1,
                }


class DependencyGraphBuilder:
    """
    Builds the file-level directed dependency graph G = (V, E, X)
    Edge convention: A -> B means file A depends on file B (e.g. A imports B).
    """

    def __init__(self, repository_path: Path):
        self.repository_path = Path(repository_path).resolve()
        self._cache_mtimes: Dict[str, float] = {}
        self._cached_graph: Optional[nx.DiGraph] = None
        self._cached_node_features: Optional[Dict[str, List[float]]] = None
        self._cached_module_map: Optional[Dict[str, str]] = None
        self._cached_file_results: Optional[Dict[str, any]] = None

    def _discover_python_files(self) -> List[Path]:
        """Discover all python files not in excluded directories."""
        py_files = []
        for p in self.repository_path.rglob("*.py"):
            if not p.is_file():
                continue
            rel_parts = set(p.relative_to(self.repository_path).parts)
            if rel_parts.intersection(DEFAULT_EXCLUDED_DIRS):
                continue
            py_files.append(p)
        py_files.sort()
        return py_files

    def _build_module_map(self, file_paths: List[Path]) -> Dict[str, str]:
        """
        Map Python module paths to relative file paths.
        e.g., 'services.user_service' -> 'services/user_service.py'
        """
        module_map: Dict[str, str] = {}
        for p in file_paths:
            rel = p.relative_to(self.repository_path)
            rel_str = rel.as_posix()
            mod_parts = rel.with_suffix("").parts
            mod_name = ".".join(mod_parts)
            module_map[mod_name] = rel_str
            # Also support base name if unique
            base_mod = rel.stem
            if base_mod not in module_map:
                module_map[base_mod] = rel_str
        return module_map

    def _check_cache_validity(self, py_files: List[Path]) -> bool:
        """Return True if files and mtimes have not changed since last build."""
        if self._cached_graph is None or self._cached_node_features is None:
            return False

        current_files = {p.relative_to(self.repository_path).as_posix(): p.stat().st_mtime for p in py_files}
        return current_files == self._cache_mtimes

    def build_graph(self, force_rebuild: bool = False) -> Tuple[nx.DiGraph, Dict[str, int], Dict[int, str]]:
        """
        Construct or retrieve the file-level dependency graph.
        Returns:
          - graph: NetworkX DiGraph where nodes are file paths and edges represent 'A depends on B'
          - file_to_idx: mapping from file_path string to integer node index
          - idx_to_file: mapping from integer node index to file_path string
        """
        py_files = self._discover_python_files()

        if not force_rebuild and self._check_cache_validity(py_files):
            graph = self._cached_graph
        else:
            graph = nx.DiGraph()
            module_map = self._build_module_map(py_files)
            file_results = {}
            mtimes = {}

            # First pass: parse all files and add nodes
            for p in py_files:
                rel_path = p.relative_to(self.repository_path).as_posix()
                mtimes[rel_path] = p.stat().st_mtime
                parsed = PythonAstAnalyzer.parse_python_file(p)
                file_results[rel_path] = parsed
                graph.add_node(
                    rel_path,
                    type="file",
                    loc=parsed.get("loc", 0),
                    complexity=parsed.get("total_complexity", 1),
                    language="python",
                )

            # Second pass: resolve dependencies (A -> B means A depends on B)
            for rel_path, parsed in file_results.items():
                current_file_dir = Path(rel_path).parent

                for imp in parsed.get("imports", []):
                    module = imp.get("module", "")
                    level = imp.get("level", 0)
                    target_file = None

                    # Handle relative imports (e.g. from .models import user)
                    if level and level > 0:
                        resolved_dir = current_file_dir
                        for _ in range(level - 1):
                            resolved_dir = resolved_dir.parent
                        candidate = (resolved_dir / module.replace(".", "/")).as_posix() + ".py"
                        if candidate in file_results:
                            target_file = candidate
                        elif (resolved_dir / module.replace(".", "/") / "__init__.py").as_posix() in file_results:
                            target_file = (resolved_dir / module.replace(".", "/") / "__init__.py").as_posix()

                    # Handle absolute / package imports
                    if not target_file:
                        if module in module_map:
                            target_file = module_map[module]
                        else:
                            # Try prefix matching (e.g. services.user_service.UserService -> services/user_service.py)
                            parts = module.split(".")
                            for i in range(len(parts), 0, -1):
                                prefix = ".".join(parts[:i])
                                if prefix in module_map:
                                    target_file = module_map[prefix]
                                    break

                    if target_file and target_file in graph and target_file != rel_path:
                        # Edge direction: rel_path depends on target_file
                        graph.add_edge(
                            rel_path,
                            target_file,
                            type="DEPENDS_ON",
                            relation="IMPORTS",
                            line=imp.get("line"),
                        )

            # Cache results
            self._cache_mtimes = mtimes
            self._cached_graph = graph
            self._cached_module_map = module_map
            self._cached_file_results = file_results
            self._cached_node_features = None  # Recompute features

        # Maintain consistent index ordering (sorted by relative path)
        sorted_files = sorted(graph.nodes())
        file_to_idx = {f: i for i, f in enumerate(sorted_files)}
        idx_to_file = {i: f for i, f in enumerate(sorted_files)}

        return graph, file_to_idx, idx_to_file

    def extract_node_features(
        self,
        graph: nx.DiGraph,
        file_to_idx: Dict[str, int],
        historical_commit_window: int = 100,
    ) -> Tuple[List[str], List[List[float]], Dict[str, Dict[str, float]]]:
        """
        Extract node-level features strictly adhering to the schema:
          1. fan_in: number of other files that directly depend on this file (in_degree)
          2. fan_out: number of other files this file directly depends on (out_degree)
          3. change_frequency: historical commits touching this file
          4. lines_of_code: LOC
          5. cyclomatic_complexity: code complexity
          6. co_change_breadth: number of distinct files co-committed with this file

        Returns:
          - feature_names: List[str]
          - feature_matrix: List[List[float]] ordered by node index
          - feature_dict_by_file: Dict[file_path, {feature_name: value}]
        """
        change_freq, co_change_sets, _ = get_commit_history_for_files(
            self.repository_path, max_commits=historical_commit_window
        )

        n_nodes = len(file_to_idx)
        feature_matrix = [[0.0] * len(FEATURE_NAMES) for _ in range(n_nodes)]
        feature_dict: Dict[str, Dict[str, float]] = {}

        for file_path, idx in file_to_idx.items():
            node_data = graph.nodes.get(file_path, {})

            # Fan-in: in-degree (files depending on this file)
            fan_in = float(graph.in_degree(file_path)) if file_path in graph else 0.0

            # Fan-out: out-degree (files this file depends on)
            fan_out = float(graph.out_degree(file_path)) if file_path in graph else 0.0

            # Change frequency from Git history (default 0 for new untracked/uncommitted files)
            freq = float(change_freq.get(file_path, 0))

            # Lines of code
            loc = float(node_data.get("loc", 0.0))

            # Cyclomatic complexity
            complexity = float(node_data.get("complexity", 1.0))

            # Co-change breadth (distinct files committed alongside this file)
            co_breadth = float(len(co_change_sets.get(file_path, set())))

            row = [fan_in, fan_out, freq, loc, complexity, co_breadth]
            feature_matrix[idx] = row
            feature_dict[file_path] = {
                "fan_in": fan_in,
                "fan_out": fan_out,
                "change_frequency": freq,
                "lines_of_code": loc,
                "cyclomatic_complexity": complexity,
                "co_change_breadth": co_breadth,
            }

        return FEATURE_NAMES, feature_matrix, feature_dict

    def extract_pair_features(
        self,
        changed_file: str,
        candidate_file: str,
        graph: nx.DiGraph,
        pair_co_changes: Optional[Dict[Tuple[str, str], int]] = None,
    ) -> List[float]:
        """
        Extract pair-specific features between a changed file c and candidate file v:
          1. is_direct_dependency: 1.0 if c->v or v->c, else 0.0
          2. shortest_path_distance: undirected shortest path distance (or large constant if unreachable)
          3. pair_co_change_frequency: number of times c and v changed together historically
        """
        # Direct dependency (in either direction)
        is_direct = 1.0 if (
            graph.has_edge(changed_file, candidate_file)
            or graph.has_edge(candidate_file, changed_file)
        ) else 0.0

        # Shortest path distance in undirected graph
        undirected_g = graph.to_undirected(as_view=True)
        try:
            distance = float(nx.shortest_path_length(undirected_g, changed_file, candidate_file))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            distance = 99.0  # Unreachable sentinel distance

        # Historical co-change
        pair_freq = 0.0
        if pair_co_changes:
            key = (min(changed_file, candidate_file), max(changed_file, candidate_file))
            pair_freq = float(pair_co_changes.get(key, 0))

        return [is_direct, distance, pair_freq]
