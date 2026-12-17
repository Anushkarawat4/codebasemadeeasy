"use client";

import { useEffect, useMemo, useState } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  Handle,
  Position,
  type Node,
  type Edge,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";

type GraphNodeData = {
  label?: string;
  name?: string;
  type?: string;
  loc?: number;
  sloc?: number;
  lloc?: number;
  complexity?: number;
  complexity_rank?: string;
  mi?: number;
  mi_rank?: string;
  fan_in?: number;
  fan_out?: number;
  [key: string]: unknown;
};

type RawNode = {
  id: string;
  type: string;
  [key: string]: unknown;
};

type RawEdge = {
  source: string;
  target: string;
  type: string;
};

type GraphData = {
  nodes: RawNode[];
  edges: RawEdge[];
};

type Props = {
  onNodeSelect?: (node: Node) => void;
};

const nodeColors: Record<string, string> = {
  file: "#1c3151",
  class: "#173d36",
  method: "#44351c",
  function: "#352b54",
};

function shortName(id: string) {
  return id.split("::").pop()?.split("/").pop() || id;
}

function CodeNode({ data }: NodeProps<Node<GraphNodeData>>) {
  const type = data.type || "node";

  return (
    <div className="code-node">
      <Handle type="target" position={Position.Top} />
      <div className="code-node-name">
        {data.name || data.label || "Unnamed"}
      </div>
      <div className="code-node-type">{type}</div>
      {typeof data.complexity === "number" && (
        <div className="code-node-meta">
          Complexity {data.complexity}
        </div>
      )}
      <Handle type="source" position={Position.Bottom} />
    </div>
  );
}

const nodeTypes = { codeNode: CodeNode };

export default function CodeGraph({ onNodeSelect }: Props) {
  const [graph, setGraph] = useState<GraphData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [nodeFilter, setNodeFilter] = useState("all");
  const [edgeFilter, setEdgeFilter] = useState("all");

  useEffect(() => {
    let cancelled = false;

    fetch("/graph.json")
      .then((response) => {
        if (!response.ok) {
          throw new Error(`Could not load graph.json (${response.status})`);
        }
        return response.json();
      })
      .then((data: GraphData) => {
        if (cancelled) return;

        if (!Array.isArray(data.nodes) || !Array.isArray(data.edges)) {
          throw new Error("graph.json must contain nodes and edges arrays");
        }

        setGraph(data);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const nodeTypesAvailable = useMemo(
    () => [...new Set((graph?.nodes || []).map((node) => node.type))].sort(),
    [graph]
  );

  const edgeTypesAvailable = useMemo(
    () => [...new Set((graph?.edges || []).map((edge) => edge.type))].sort(),
    [graph]
  );

  const visibleNodes = useMemo(() => {
    if (!graph) return [];

    const query = search.toLowerCase().trim();

    return graph.nodes.filter((node) => {
      const matchesType = nodeFilter === "all" || node.type === nodeFilter;
      const matchesSearch =
        !query ||
        node.id.toLowerCase().includes(query) ||
        shortName(node.id).toLowerCase().includes(query) ||
        String(node.name || "").toLowerCase().includes(query);

      return matchesType && matchesSearch;
    });
  }, [graph, search, nodeFilter]);

  const visibleNodeIds = useMemo(
    () => new Set(visibleNodes.map((node) => node.id)),
    [visibleNodes]
  );

  const nodes: Node[] = useMemo(
    () =>
      visibleNodes.map((node, index) => ({
        id: node.id,
        type: "codeNode",
        position: {
          x: 70 + (index % 4) * 240,
          y: 70 + Math.floor(index / 4) * 155,
        },
        data: {
          ...node,
          label: shortName(node.id),
          name: String(node.name || shortName(node.id)),
          type: node.type,
        },
        style: {
          background: nodeColors[node.type] || "#27334b",
          border: "1px solid #536581",
          borderRadius: 10,
          width: 195,
          color: "#edf2fc",
          padding: 0,
        },
      })),
    [visibleNodes]
  );

  const edges: Edge[] = useMemo(() => {
    if (!graph) return [];

    return graph.edges
      .filter(
        (edge) =>
          visibleNodeIds.has(edge.source) &&
          visibleNodeIds.has(edge.target) &&
          (edgeFilter === "all" || edge.type === edgeFilter)
      )
      .map((edge, index) => ({
        id: `edge-${index}-${edge.source}-${edge.target}`,
        source: edge.source,
        target: edge.target,
        label: edge.type,
        type: "smoothstep",
        animated: edge.type === "CALLS",
        style: {
          stroke:
            edge.type === "IMPORTS"
              ? "#60a5fa"
              : edge.type === "DEFINES"
                ? "#a78bfa"
                : edge.type === "CALLS"
                  ? "#fbbf24"
                  : edge.type === "CREATES"
                    ? "#34d399"
                    : edge.type === "INHERITS"
                      ? "#f472b6"
                      : "#687b9d",
          strokeWidth: 1.6,
        },
        labelStyle: { fill: "#d0daed", fontSize: 10 },
        labelBgStyle: { fill: "#11182a" },
        labelBgPadding: [5, 3] as [number, number],
      }));
  }, [graph, visibleNodeIds, edgeFilter]);

  if (loading) {
    return (
      <div className="graph-message">
        <div className="loading-indicator" />
        <strong>Loading repository graph</strong>
        <p>Reading exported dependency relationships…</p>
      </div>
    );
  }

  if (error || !graph) {
    return (
      <div className="graph-message graph-error">
        <strong>Could not load the graph</strong>
        <p>{error || "No graph data is available."}</p>
        <p>Check that frontend/public/graph.json exists and is valid.</p>
      </div>
    );
  }

  return (
    <div className="graph-workspace">
      <div className="graph-toolbar">
        <input
          aria-label="Search graph nodes"
          placeholder="Search files, classes, methods…"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
        />

        <select
          aria-label="Filter node type"
          value={nodeFilter}
          onChange={(event) => setNodeFilter(event.target.value)}
        >
          <option value="all">All node types</option>
          {nodeTypesAvailable.map((type) => (
            <option key={type} value={type}>
              {type}
            </option>
          ))}
        </select>

        <select
          aria-label="Filter relationship type"
          value={edgeFilter}
          onChange={(event) => setEdgeFilter(event.target.value)}
        >
          <option value="all">All relationships</option>
          {edgeTypesAvailable.map((type) => (
            <option key={type} value={type}>
              {type}
            </option>
          ))}
        </select>

        <span className="graph-count">
          {visibleNodes.length} nodes · {edges.length} edges
        </span>
      </div>

      <div className="graph-canvas">
        {visibleNodes.length === 0 ? (
          <div className="graph-empty">
            No nodes match your search or filter.
            <button
              type="button"
              onClick={() => {
                setSearch("");
                setNodeFilter("all");
                setEdgeFilter("all");
              }}
            >
              Reset filters
            </button>
          </div>
        ) : (
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            onNodeClick={(_, node) => onNodeSelect?.(node)}
            fitView
            fitViewOptions={{ padding: 0.2 }}
            minZoom={0.1}
            maxZoom={2}
            proOptions={{ hideAttribution: true }}
          >
            <Background color="#34415c" gap={22} size={1} />
            <Controls />
          </ReactFlow>
        )}
      </div>

      <div className="graph-legend">
        {Object.entries(nodeColors).map(([type, color]) => (
          <div className="legend-item" key={type}>
            <span className="legend-dot" style={{ background: color }} />
            <span>{type}</span>
          </div>
        ))}
      </div>
    </div>
  );
}