import json
from pathlib import Path


def export_graph(
    graph,
    output_path
):

    data = {
        "nodes": [],
        "edges": []
    }

    # ==========================================================
    # NODES
    # ==========================================================

    for node, attributes in graph.nodes(
        data=True
    ):

        node_data = {
            "id": str(node)
        }

        for key, value in attributes.items():

            node_data[key] = value

        data["nodes"].append(
            node_data
        )

    # ==========================================================
    # EDGES
    # ==========================================================

    for source, target, attributes in graph.edges(
        data=True
    ):

        edge_data = {

            "source": str(source),

            "target": str(target)
        }

        for key, value in attributes.items():

            edge_data[key] = value

        data["edges"].append(
            edge_data
        )

    # ==========================================================
    # SAVE
    # ==========================================================

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2
        )

    print(
        f"\nGraph JSON saved to: {output_path}"
    )