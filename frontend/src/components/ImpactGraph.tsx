"use client";

import React, { useMemo } from "react";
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

export type ImpactNodeData = {
  label: string;
  id: string;
  status_style: "CHANGED" | "IMPACT_HIGH" | "IMPACT_MEDIUM" | "IMPACT_LOW" | "NORMAL";
  is_changed?: boolean;
  impact_score?: number | null;
  tier?: string | null;
  rank?: number | null;
  relationship?: string | null;
  features?: Record<string, number>;
  loc?: number;
  complexity?: number;
  isHighlighted?: boolean;
};

// Custom ReactFlow Node for Impact Visualization
function ImpactFileNode({ data }: NodeProps<Node<ImpactNodeData>>) {
  const { label, status_style, impact_score, rank, isHighlighted } = data;

  let borderColor = "#2b3b55";
  let bgGradient = "linear-gradient(145deg, #10192b, #0c1220)";
  let badgeColor = "#7c9cff";
  let badgeText = "FILE";

  if (status_style === "CHANGED") {
    borderColor = "#f59e0b"; // Amber/Orange
    bgGradient = "linear-gradient(145deg, #3d2407, #211303)";
    badgeColor = "#f59e0b";
    badgeText = "MODIFIED FILE";
  } else if (status_style === "IMPACT_HIGH") {
    borderColor = "#ef4444"; // Red/Crimson
    bgGradient = "linear-gradient(145deg, #3f1111, #220808)";
    badgeColor = "#ef4444";
    badgeText = "HIGH IMPACT";
  } else if (status_style === "IMPACT_MEDIUM") {
    borderColor = "#eab308"; // Yellow/Gold
    bgGradient = "linear-gradient(145deg, #392b0b, #1d1504)";
    badgeColor = "#eab308";
    badgeText = "MEDIUM IMPACT";
  } else if (status_style === "IMPACT_LOW") {
    borderColor = "#06b6d4"; // Cyan
    bgGradient = "linear-gradient(145deg, #0e2d3e, #061822)";
    badgeColor = "#06b6d4";
    badgeText = "LOW IMPACT";
  }

  const isGlow = isHighlighted || status_style === "CHANGED" || status_style === "IMPACT_HIGH";

  return (
    <div
      style={{
        padding: "10px 14px",
        borderRadius: "10px",
        background: bgGradient,
        border: `2px solid ${borderColor}`,
        minWidth: "160px",
        maxWidth: "240px",
        boxShadow: isGlow ? `0 0 16px ${borderColor}66` : "0 4px 12px rgba(0,0,0,0.4)",
        cursor: "pointer",
        color: "#e8eef9",
        transition: "all 0.2s ease",
      }}
    >
      <Handle type="target" position={Position.Top} style={{ background: borderColor }} />
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
        <span
          style={{
            fontSize: "9px",
            fontWeight: 750,
            letterSpacing: "0.8px",
            color: badgeColor,
            textTransform: "uppercase",
          }}
        >
          {badgeText}
        </span>
        {rank && (
          <span
            style={{
              fontSize: "10px",
              fontWeight: 700,
              background: borderColor,
              color: "#fff",
              padding: "1px 5px",
              borderRadius: "4px",
            }}
          >
            #{rank}
          </span>
        )}
      </div>

      <div style={{ fontWeight: 700, fontSize: "12px", wordBreak: "break-all", marginBottom: "4px" }}>
        {label}
      </div>

      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "10px", color: "#8494ad" }}>
        <span>LOC: {data.loc ?? 0}</span>
        {impact_score !== undefined && impact_score !== null && (
          <span style={{ color: badgeColor, fontWeight: 700 }}>
            Score: {impact_score.toFixed(3)}
          </span>
        )}
      </div>

      <Handle type="source" position={Position.Bottom} style={{ background: borderColor }} />
    </div>
  );
}

const nodeTypes = { impactNode: ImpactFileNode };

export type RawImpactNode = {
  id: string;
  label: string;
  status_style: "CHANGED" | "IMPACT_HIGH" | "IMPACT_MEDIUM" | "IMPACT_LOW" | "NORMAL";
  is_changed?: boolean;
  impact_score?: number | null;
  tier?: string | null;
  rank?: number | null;
  relationship?: string | null;
  features?: Record<string, number>;
  loc?: number;
  complexity?: number;
};

export type RawImpactEdge = {
  id: string;
  source: string;
  target: string;
  type?: string;
  relation?: string;
};

type ImpactGraphProps = {
  rawNodes: RawImpactNode[];
  rawEdges: RawImpactEdge[];
  highlightedPath?: string[];
  selectedNodeId?: string | null;
  onSelectNode?: (nodeId: string) => void;
};

export default function ImpactGraph({
  rawNodes,
  rawEdges,
  highlightedPath = [],
  selectedNodeId = null,
  onSelectNode,
}: ImpactGraphProps) {
  // Compute grid/circular layout coordinates for nodes
  const nodes: Node<ImpactNodeData>[] = useMemo(() => {
    if (!rawNodes || rawNodes.length === 0) return [];

    const total = rawNodes.length;
    const cols = Math.max(2, Math.ceil(Math.sqrt(total * 1.5)));
    const spacingX = 260;
    const spacingY = 140;

    const pathSet = new Set(highlightedPath);

    return rawNodes.map((rn, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);

      // Offset odd rows slightly for visual clarity
      const posX = col * spacingX + (row % 2 === 1 ? 40 : 0);
      const posY = row * spacingY;

      const isHighlighted = pathSet.has(rn.id) || selectedNodeId === rn.id;

      return {
        id: rn.id,
        type: "impactNode",
        position: { x: posX, y: posY },
        data: {
          ...rn,
          isHighlighted,
        },
      };
    });
  }, [rawNodes, highlightedPath, selectedNodeId]);

  const edges: Edge[] = useMemo(() => {
    if (!rawEdges) return [];

    const pathSet = new Set<string>();
    if (highlightedPath && highlightedPath.length > 1) {
      for (let i = 0; i < highlightedPath.length - 1; i++) {
        pathSet.add(`${highlightedPath[i]}->${highlightedPath[i + 1]}`);
        pathSet.add(`${highlightedPath[i + 1]}->${highlightedPath[i]}`);
      }
    }

    return rawEdges.map((e) => {
      const isPathEdge = pathSet.has(`${e.source}->${e.target}`) || pathSet.has(`${e.target}->${e.source}`);

      return {
        id: e.id,
        source: e.source,
        target: e.target,
        animated: isPathEdge,
        style: {
          stroke: isPathEdge ? "#ef4444" : "#3b4f74",
          strokeWidth: isPathEdge ? 3 : 1.5,
          opacity: highlightedPath.length > 0 && !isPathEdge ? 0.25 : 0.85,
        },
      };
    });
  }, [rawEdges, highlightedPath]);

  return (
    <div style={{ width: "100%", height: "550px", background: "#0a0f1d", borderRadius: "12px", overflow: "hidden" }}>
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodeClick={(_, node) => onSelectNode && onSelectNode(node.id)}
        fitView
      >
        <Background color="#162238" gap={20} size={1.5} />
        <Controls />
      </ReactFlow>
    </div>
  );
}
