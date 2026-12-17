"use client";

import { useState } from "react";
import type { Node } from "@xyflow/react";
import AnalysisNav from "@/components/AnalysisNav";
import CodeGraph from "@/components/CodeGraph";

export default function GraphPage() {
  const [selectedNode, setSelectedNode] = useState<Node | null>(null);

  return (
    <main className="dashboard-page">
      <header className="dashboard-heading">
        <div>
          <div className="section-label">SOFTWARE ARCHITECTURE</div>
          <h1>Dependency Graph</h1>
          <p>Explore relationships between files, classes, functions and methods.</p>
        </div>
      </header>

      <AnalysisNav />

      <div className="standalone-graph">
        <CodeGraph onNodeSelect={setSelectedNode} />
      </div>

      <section className="dashboard-card graph-selection-panel">
        <h2>Selected node</h2>
        {selectedNode ? (
          <>
            <p>
              <strong>
                {String(
                  (selectedNode.data as Record<string, unknown>).name ??
                    selectedNode.id
                )}
              </strong>
            </p>
            <p className="table-muted">ID: {selectedNode.id}</p>
            <p className="table-muted">
              Type:{" "}
              {String(
                (selectedNode.data as Record<string, unknown>).type ?? "Unknown"
              )}
            </p>
            <pre className="node-json">
              {JSON.stringify(selectedNode.data, null, 2)}
            </pre>
          </>
        ) : (
          <p className="muted">Click a graph node to inspect its exported data.</p>
        )}
      </section>
    </main>
  );
}