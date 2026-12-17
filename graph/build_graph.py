
import json
from pathlib import Path

import networkx as nx


# ==========================================================
# LOAD STATIC METRICS
# ==========================================================

def load_static_metrics(report_path="reports/static_metrics.json"):
    """Load Radon metrics indexed by repository-relative file path."""
    path = Path(report_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Static metrics report not found: {path}. "
            "Run analysis.static_metrics first."
        )

    report = json.loads(path.read_text(encoding="utf-8"))

    return {
        item["file"].replace("\\", "/"): item
        for item in report["files"]
    }


# ==========================================================
# INDEX RADON COMPLEXITY BLOCKS
# ==========================================================

def index_radon_blocks(static_metrics):
    """Index Radon blocks by file, name, and starting line."""
    index = {}

    for file_path, metrics in static_metrics.items():
        blocks = metrics.get("complexity", {}).get("blocks", [])

        for block in blocks:
            key = (
                file_path,
                block["name"],
                block["line"],
            )
            index[key] = block

    return index


# ==========================================================
# BUILD GRAPH
# ==========================================================

def build_graph(repository_results, module_map):
    graph = nx.MultiDiGraph()

    static_metrics = load_static_metrics()
    radon_blocks = index_radon_blocks(static_metrics)

    # ------------------------------------------------------
    # Helper: add a node only once
    # ------------------------------------------------------

    def add_node(node_id, node_type, **attributes):
        if node_id not in graph:
            graph.add_node(
                node_id,
                type=node_type,
                **attributes
            )

    # ------------------------------------------------------
    # FILE NODES
    # ------------------------------------------------------

    for file, analysis in repository_results.items():
        normalized_file = file.replace("\\", "/")
        metrics = static_metrics.get(normalized_file, {})

        raw = metrics.get("raw", {})
        halstead = metrics.get("halstead", {})
        maintainability = metrics.get("maintainability", {})

        add_node(
            file,
            "file",
            loc=raw.get("loc", analysis["loc"]),
            sloc=raw.get("sloc"),
            lloc=raw.get("lloc"),
            comments=raw.get("comments"),
            single_comments=raw.get("single_comments"),
            multiline_strings=raw.get("multiline_strings"),
            blank_lines=raw.get("blank"),
            halstead_volume=halstead.get("volume"),
            halstead_difficulty=halstead.get("difficulty"),
            halstead_effort=halstead.get("effort"),
            maintainability_index=maintainability.get("index"),
            maintainability_rank=maintainability.get("rank"),
            module=analysis["module_name"],
        )

    # ------------------------------------------------------
    # IMPORT EDGES
    # ------------------------------------------------------

    for file, analysis in repository_results.items():
        for import_info in analysis["imports"]:
            module = import_info["module"]
            target_file = module_map.get(module)

            if target_file and target_file in graph:
                graph.add_edge(
                    file,
                    target_file,
                    type="IMPORTS",
                    line=import_info.get("line"),
                    module=module,
                )

    # ------------------------------------------------------
    # TOP-LEVEL FUNCTIONS
    # ------------------------------------------------------

    for file, analysis in repository_results.items():
        normalized_file = file.replace("\\", "/")

        for function in analysis["functions"]:
            function_id = f"{file}::{function['name']}"

            radon_block = radon_blocks.get(
                (
                    normalized_file,
                    function["name"],
                    function["line"],
                ),
                {},
            )

            add_node(
                function_id,
                "function",
                line=function["line"],
                end_line=function["end_line"],
                loc=function["loc"],
                parameters=function["parameters"],
                complexity=function["complexity"],
                radon_complexity=radon_block.get(
                    "cyclomatic_complexity"
                ),
                radon_complexity_rank=radon_block.get(
                    "complexity_rank"
                ),
                nesting_depth=function.get("nesting_depth", 0),
                return_count=function.get("return_count", 0),
                decorators=function.get("decorators", 0),
                is_async=function.get("is_async", False),
            )

            graph.add_edge(
                file,
                function_id,
                type="DEFINES",
            )

    # ------------------------------------------------------
    # CLASSES AND METHODS
    # ------------------------------------------------------

    for file, analysis in repository_results.items():
        normalized_file = file.replace("\\", "/")

        for class_info in analysis["classes"]:
            class_id = f"{file}::{class_info['name']}"

            class_loc = (
                class_info["end_line"]
                - class_info["line"]
                + 1
            )

            methods = class_info["methods"]

            add_node(
                class_id,
                "class",
                line=class_info["line"],
                end_line=class_info["end_line"],
                loc=class_loc,
                methods_count=len(methods),
                bases=class_info.get("bases", []),
                decorators=class_info.get("decorators", 0),
            )

            graph.add_edge(
                file,
                class_id,
                type="DEFINES",
            )

            for method in methods:
                method_id = (
                    f"{class_id}::{method['name']}"
                )

                radon_block = radon_blocks.get(
                    (
                        normalized_file,
                        method["name"],
                        method["line"],
                    ),
                    {},
                )

                add_node(
                    method_id,
                    "method",
                    line=method["line"],
                    end_line=method["end_line"],
                    loc=method["loc"],
                    parameters=method["parameters"],
                    complexity=method.get("complexity", 1),
                    radon_complexity=radon_block.get(
                        "cyclomatic_complexity"
                    ),
                    radon_complexity_rank=radon_block.get(
                        "complexity_rank"
                    ),
                    nesting_depth=method.get("nesting_depth", 0),
                    return_count=method.get("return_count", 0),
                    decorators=method.get("decorators", 0),
                    is_async=method.get("is_async", False),
                )

                graph.add_edge(
                    class_id,
                    method_id,
                    type="DEFINES",
                )

    # ------------------------------------------------------
    # INHERITANCE
    # ------------------------------------------------------

    for file, analysis in repository_results.items():
        for inheritance in analysis["inheritance"]:
            child_id = (
                f"{file}::{inheritance['child']}"
            )

            parent_id = find_class(
                graph,
                inheritance["parent"],
            )

            if parent_id:
                graph.add_edge(
                    child_id,
                    parent_id,
                    type="INHERITS",
                    line=inheritance.get("line"),
                )

    # ------------------------------------------------------
    # VARIABLE TYPE MAP
    # ------------------------------------------------------

    variable_types = {}

    for file, analysis in repository_results.items():
        for variable in analysis["variables"]:
            key = make_variable_key(file, variable)
            variable_types[key] = variable["type"]

    # ------------------------------------------------------
    # CALLS AND CONSTRUCTOR RELATIONSHIPS
    # ------------------------------------------------------

    for file, analysis in repository_results.items():
        for call in analysis["calls"]:
            call_name = call["name"]
            receiver = call["receiver"]
            caller = call["caller"]
            caller_class = call["caller_class"]
            is_constructor = call.get(
                "is_constructor", False
            )

            caller_id = resolve_caller(
                file,
                caller,
                caller_class,
                graph,
            )

            if caller_id is None:
                continue

            # Constructor: User(...)
            if is_constructor:
                class_id = find_class(graph, call_name)

                if class_id:
                    graph.add_edge(
                        caller_id,
                        class_id,
                        type="CREATES",
                        line=call.get("line"),
                    )

                continue

            # Method call: object.method(...)
            target_id = resolve_method_call(
                graph,
                file,
                caller,
                caller_class,
                call_name,
                receiver,
                variable_types,
            )

            if target_id:
                graph.add_edge(
                    caller_id,
                    target_id,
                    type="CALLS",
                    line=call.get("line"),
                )

    # ------------------------------------------------------
    # GRAPH METRICS
    # ------------------------------------------------------

    calculate_graph_metrics(graph)

    return graph


# ==========================================================
# VARIABLE KEY
# ==========================================================

def make_variable_key(file, variable):
    return (
        file,
        variable.get("class"),
        variable.get("function"),
        variable["name"],
    )


# ==========================================================
# FIND CLASS
# ==========================================================

def find_class(graph, class_name):
    matches = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") == "class"
        and node.endswith(f"::{class_name}")
    ]

    return matches[0] if len(matches) == 1 else None


# ==========================================================
# RESOLVE METHOD CALL
# ==========================================================

def resolve_method_call(
    graph,
    file,
    caller,
    caller_class,
    method_name,
    receiver,
    variable_types,
):
    # Resolve a receiver using the variable type map.
    if receiver:
        variable_key = (
            file,
            caller_class,
            caller,
            receiver,
        )

        receiver_type = variable_types.get(variable_key)

        if receiver_type:
            class_id = find_class(graph, receiver_type)

            if class_id:
                method_id = f"{class_id}::{method_name}"

                if (
                    method_id in graph
                    and graph.nodes[method_id].get("type") == "method"
                ):
                    return method_id

    # Resolve self.method().
    if receiver == "self" and caller_class:
        class_id = find_class(graph, caller_class)

        if class_id:
            method_id = f"{class_id}::{method_name}"

            if method_id in graph:
                return method_id

    # Fallback only if the method name is unique.
    return find_unique_method(graph, method_name)


# ==========================================================
# FIND UNIQUE METHOD
# ==========================================================

def find_unique_method(graph, method_name):
    matches = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") == "method"
        and node.endswith(f"::{method_name}")
    ]

    return matches[0] if len(matches) == 1 else None


# ==========================================================
# RESOLVE CALLER
# ==========================================================

def resolve_caller(file, caller, caller_class, graph):
    if caller is None:
        return None

    if caller_class:
        method_id = (
            f"{file}::{caller_class}::{caller}"
        )

        if method_id in graph:
            return method_id

    function_id = f"{file}::{caller}"

    if function_id in graph:
        return function_id

    return None


# ==========================================================
# GRAPH METRICS
# ==========================================================

def calculate_graph_metrics(graph):
    """
    Calculate legacy and relationship-specific graph metrics.

    Import and call metrics are computed on separate projections.
    Fan-in/out count distinct neighboring nodes in those projections.
    """

    # Legacy metrics retained for frontend compatibility.
    for node in graph.nodes:
        graph.nodes[node]["fan_in"] = graph.in_degree(node)
        graph.nodes[node]["fan_out"] = graph.out_degree(node)

    try:
        centrality = nx.betweenness_centrality(graph)

        for node, value in centrality.items():
            graph.nodes[node]["betweenness"] = value

    except Exception:
        for node in graph.nodes:
            graph.nodes[node]["betweenness"] = 0.0

    # Import-only graph.
    file_nodes = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") == "file"
    ]

    import_graph = nx.DiGraph()
    import_graph.add_nodes_from(file_nodes)

    for source, target, data in graph.edges(data=True):
        if (
            data.get("type") == "IMPORTS"
            and source in import_graph
            and target in import_graph
        ):
            import_graph.add_edge(source, target)

    # Function/method call graph.
    callable_nodes = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") in ("function", "method")
    ]

    call_graph = nx.DiGraph()
    call_graph.add_nodes_from(callable_nodes)

    for source, target, data in graph.edges(data=True):
        if (
            data.get("type") == "CALLS"
            and source in call_graph
            and target in call_graph
        ):
            call_graph.add_edge(source, target)

    import_centrality = nx.betweenness_centrality(import_graph)
    call_centrality = nx.betweenness_centrality(call_graph)

    # Attach metrics to all nodes; inapplicable values are zero.
    for node, data in graph.nodes(data=True):
        data["fan_in_imports"] = (
            import_graph.in_degree(node)
            if node in import_graph else 0
        )
        data["fan_out_imports"] = (
            import_graph.out_degree(node)
            if node in import_graph else 0
        )
        data["fan_in_calls"] = (
            call_graph.in_degree(node)
            if node in call_graph else 0
        )
        data["fan_out_calls"] = (
            call_graph.out_degree(node)
            if node in call_graph else 0
        )
        data["betweenness_imports"] = import_centrality.get(
            node, 0.0
        )
        data["betweenness_calls"] = call_centrality.get(
            node, 0.0
        )
