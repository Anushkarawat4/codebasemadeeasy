import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx


def visualize_graph(graph):

    plt.figure(figsize=(10, 7))

    pos = nx.spring_layout(graph, seed=42)

    nx.draw(
        graph,
        pos,
        with_labels=True,
        node_size=2500,
        font_size=10,
        arrows=True
    )

    edge_labels = nx.get_edge_attributes(graph, "type")

    nx.draw_networkx_edge_labels(
        graph,
        pos,
        edge_labels=edge_labels,
        font_size=8
    )

    plt.title("Software Architecture Graph")

    plt.savefig("output/code_graph.png", bbox_inches="tight")

    plt.close()

    print("\nGraph saved to: output/code_graph.png")