from parser.repository_parser import analyze_repository
from graph.build_graph import build_graph
from graph.export_graph import export_graph


repository_path = (
    r"test_repos\CodeAnalyzerTest"
)


# ==========================================================
# ANALYZE
# ==========================================================

results, module_map = analyze_repository(
    repository_path
)


# ==========================================================
# MODULE MAP
# ==========================================================

print("\nMODULE MAP")
print("==============================")

for module, file in module_map.items():

    print(
        module,
        "->",
        file
    )


# ==========================================================
# BUILD GRAPH
# ==========================================================

graph = build_graph(

    results,

    module_map
)


# ==========================================================
# NODES
# ==========================================================

print("\nNODES")
print("==============================")

for node, data in graph.nodes(
    data=True
):

    print(
        node,
        "->",
        data
    )


# ==========================================================
# EDGES
# ==========================================================

print("\nEDGES")
print("==============================")

for source, target, data in graph.edges(
    data=True
):

    print(
        source,
        "->",
        target,
        data
    )


# ==========================================================
# EXPORT
# ==========================================================

export_graph(

    graph,

    "frontend/public/graph.json"
)