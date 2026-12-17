"use client";

import React, { useEffect, useState, useMemo } from "react";
import AnalysisNav from "@/components/AnalysisNav";
import ImpactGraph, { RawImpactNode, RawImpactEdge } from "@/components/ImpactGraph";

type GitChange = {
  path: string;
  old_path?: string | null;
  status: string;
  status_category: string;
  is_staged: boolean;
  is_unstaged: boolean;
  language: string;
  is_supported: boolean;
};

type CommitInfo = {
  hash: string;
  short_hash: string;
  author: string;
  email: string;
  date: string;
  message: string;
};

type ModelStatus = {
  is_loaded: boolean;
  device: string;
  checkpoint_path?: string | null;
  has_gpu: boolean;
  load_error?: string | null;
  config?: Record<string, unknown>;
  feature_names?: string[];
  required_checkpoint_path?: string;
  required_config_path?: string;
};

type RepoStatus = {
  repository_name: string;
  repository_path: string;
  branch: string;
  latest_commit: CommitInfo;
  total_supported_files: number;
  total_graph_nodes: number;
  total_graph_edges: number;
  detected_changes_count: number;
  changes: GitChange[];
  model_status: ModelStatus;
};

type RankedCandidate = {
  rank: number;
  file_path: string;
  impact_score: number;
  tier: "HIGH" | "MEDIUM" | "LOW";
  relationship: string;
  graph_distance: number | null;
  source_changed_file: string;
  dependency_path: string[];
  features?: Record<string, number>;
};

type AnalysisResult = {
  analysis_id: string;
  repository: string;
  changed_files: string[];
  total_candidates_scored: number;
  rankings: RankedCandidate[];
  decorated_graph: {
    nodes: RawImpactNode[];
    edges: RawImpactEdge[];
  };
};

type ApiErrorDetail = {
  error?: string;
  message?: string;
  instructions?: string;
};

export default function ImpactAnalysisPage() {
  const [repoStatus, setRepoStatus] = useState<RepoStatus | null>(null);
  const [repoPathInput, setRepoPathInput] = useState("");
  const [isLoadingRepo, setIsLoadingRepo] = useState(false);
  const [repoError, setRepoError] = useState("");

  const [activeDiffFile, setActiveDiffFile] = useState<string | null>(null);
  const [diffContent, setDiffContent] = useState<string>("");
  const [isLoadingDiff, setIsLoadingDiff] = useState(false);

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState<ApiErrorDetail | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);

  const [selectedCandidate, setSelectedCandidate] = useState<RankedCandidate | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [displayCount, setDisplayCount] = useState<number>(5);

  const [defaultGraph, setDefaultGraph] = useState<{ nodes: RawImpactNode[]; edges: RawImpactEdge[] }>({
    nodes: [],
    edges: [],
  });

  const fetchGraphData = () => {
    fetch("/api/repository/graph")
      .then((res) => {
        if (res.ok) return res.json();
        return null;
      })
      .then((data: { nodes: RawImpactNode[]; edges: RawImpactEdge[] } | null) => {
        if (data) {
          setDefaultGraph(data);
        }
      })
      .catch(() => {});
  };

  // Load repository status and graph on mount
  useEffect(() => {
    let cancelled = false;

    fetch("/api/repository/status")
      .then((res) => {
        if (!res.ok) {
          return res.json().then((err) => Promise.reject(new Error(err.detail || `Status error (${res.status})`)));
        }
        return res.json();
      })
      .then((data: RepoStatus) => {
        if (!cancelled) {
          setRepoStatus(data);
          setRepoPathInput(data.repository_path);
          if (data.changes.length > 0) {
            setActiveDiffFile(data.changes[0].path);
          }
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setRepoError(err instanceof Error ? err.message : String(err));
        }
      });

    fetchGraphData();

    return () => {
      cancelled = true;
    };
  }, []);

  // Fetch diff when activeDiffFile changes
  useEffect(() => {
    if (!activeDiffFile) return;
    let cancelled = false;

    fetch(`/api/repository/diff?file=${encodeURIComponent(activeDiffFile)}`)
      .then((res) => res.json())
      .then((data: { diff?: string }) => {
        if (!cancelled) {
          setDiffContent(data.diff || "# No diff available");
          setIsLoadingDiff(false);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          const msg = err instanceof Error ? err.message : String(err);
          setDiffContent(`# Error loading diff: ${msg}`);
          setIsLoadingDiff(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [activeDiffFile]);

  // Load custom repository
  const handleLoadRepository = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!repoPathInput.trim()) return;
    setIsLoadingRepo(true);
    setRepoError("");
    setAnalysisResult(null);
    setSelectedCandidate(null);
    try {
      const res = await fetch("/api/repository/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repository_path: repoPathInput.trim() }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to load repository");
      }
      setRepoStatus(data.status);
      fetchGraphData();
    } catch (err: unknown) {
      if (err instanceof Error) {
        setRepoError(err.message);
      } else {
        setRepoError(String(err));
      }
    } finally {
      setIsLoadingRepo(false);
    }
  };

  // Run impact analysis
  const handleRunAnalysis = async () => {
    if (isAnalyzing) return;
    setIsAnalyzing(true);
    setAnalysisError(null);
    try {
      const res = await fetch("/api/impact/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ aggregation: "max" }),
      });
      const data = await res.json();
      if (!res.ok) {
        if (data.detail && typeof data.detail === "object") {
          setAnalysisError(data.detail as ApiErrorDetail);
        } else {
          setAnalysisError({ message: data.detail || "Analysis request failed" });
        }
        return;
      }
      const typedResult = data as AnalysisResult;
      setAnalysisResult(typedResult);
      if (typedResult.rankings && typedResult.rankings.length > 0) {
        setSelectedCandidate(typedResult.rankings[0]);
        setSelectedNodeId(typedResult.rankings[0].file_path);
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to run impact analysis.";
      setAnalysisError({ message: msg });
    } finally {
      setIsAnalyzing(false);
    }
  };

  // Node details finder
  const selectedNodeData = useMemo(() => {
    if (!selectedNodeId) return null;
    const currentNodes = analysisResult?.decorated_graph?.nodes || defaultGraph.nodes;
    return currentNodes.find((n) => n.id === selectedNodeId) || null;
  }, [selectedNodeId, analysisResult, defaultGraph]);

  return (
    <main className="dashboard-page" style={{ padding: "24px 32px", maxWidth: "1600px", margin: "0 auto" }}>
      {/* Header */}
      <header className="dashboard-heading" style={{ marginBottom: "20px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: "16px" }}>
          <div>
            <div className="section-label">RESEARCH PIPELINE</div>
            <h1 style={{ fontSize: "28px", fontWeight: 800, margin: "4px 0" }}>
              Intelligent Change-Impact Prediction (GraphSAGE)
            </h1>
            <p style={{ color: "#8494ad", fontSize: "13px" }}>
              Dynamic runtime analysis predicting which codebase files are affected when code modifications are made.
            </p>
          </div>

          {/* Model Status Pill */}
          <div
            style={{
              padding: "10px 16px",
              borderRadius: "10px",
              border: repoStatus?.model_status?.is_loaded ? "1px solid #275a4b" : "1px solid #78350f",
              background: repoStatus?.model_status?.is_loaded ? "#0f291e" : "#281308",
              color: repoStatus?.model_status?.is_loaded ? "#85e5bb" : "#fbbf24",
              display: "flex",
              alignItems: "center",
              gap: "10px",
              fontSize: "12px",
            }}
          >
            <div
              style={{
                width: "8px",
                height: "8px",
                borderRadius: "50%",
                background: repoStatus?.model_status?.is_loaded ? "#4adea0" : "#f59e0b",
                boxShadow: repoStatus?.model_status?.is_loaded ? "0 0 8px #4adea0" : "0 0 8px #f59e0b",
              }}
            />
            <div>
              <strong>Model: </strong>
              {repoStatus?.model_status?.is_loaded ? "GraphSAGE Checkpoint Loaded" : "Checkpoint Not Loaded"}
              <span style={{ marginLeft: "8px", color: "#9ca3af", fontSize: "11px" }}>
                ({repoStatus?.model_status?.device?.toUpperCase() || "CPU"})
              </span>
            </div>
          </div>
        </div>
      </header>

      <AnalysisNav />

      {/* Model Checkpoint Missing Notice */}
      {repoStatus?.model_status && !repoStatus.model_status.is_loaded && (
        <div
          style={{
            margin: "20px 0",
            padding: "16px 20px",
            borderRadius: "10px",
            border: "1px solid #92400e",
            background: "#241208",
            color: "#fde68a",
            fontSize: "13px",
            lineHeight: 1.6,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "8px", fontWeight: 700, marginBottom: "4px" }}>
            <span>⚠️</span>
            <span>Trained Model Checkpoint Required for Live Inference</span>
          </div>
          <div>
            To run live neural impact predictions, place your trained PyTorch checkpoint at:
            <code style={{ background: "#3b1e0d", padding: "2px 6px", borderRadius: "4px", margin: "0 6px" }}>
              {repoStatus.model_status.required_checkpoint_path || "checkpoints/graphsage_impact.pt"}
            </code>
            and configuration at:
            <code style={{ background: "#3b1e0d", padding: "2px 6px", borderRadius: "4px", margin: "0 6px" }}>
              {repoStatus.model_status.required_config_path || "checkpoints/config.json"}
            </code>
          </div>
          <div style={{ marginTop: "6px", color: "#fef08a", fontSize: "12px" }}>
            * Note: Following research standards, this application never invents fake scores or mock probabilities when the trained model is missing.
          </div>
        </div>
      )}

      {/* Repository Load Form */}
      <section
        style={{
          background: "#0e1626",
          border: "1px solid #23324a",
          borderRadius: "12px",
          padding: "18px 24px",
          marginBottom: "24px",
        }}
      >
        <form onSubmit={handleLoadRepository} style={{ display: "flex", gap: "12px", alignItems: "center", flexWrap: "wrap" }}>
          <div style={{ flex: 1, minWidth: "280px" }}>
            <label style={{ display: "block", fontSize: "11px", fontWeight: 700, color: "#8294b1", marginBottom: "6px" }}>
              ACTIVE REPOSITORY PATH
            </label>
            <input
              type="text"
              value={repoPathInput}
              onChange={(e) => setRepoPathInput(e.target.value)}
              placeholder="e.g. test_repos/CodeAnalyzerTest or C:/path/to/repo"
              style={{
                width: "100%",
                padding: "9px 14px",
                background: "#080d18",
                border: "1px solid #23324a",
                borderRadius: "8px",
                color: "#e8eef9",
                fontSize: "13px",
              }}
            />
          </div>
          <button
            type="submit"
            disabled={isLoadingRepo}
            style={{
              padding: "9px 18px",
              borderRadius: "8px",
              border: "1px solid #465c88",
              background: "linear-gradient(145deg, #1e3155, #111a2c)",
              color: "#a7bcff",
              fontWeight: 700,
              cursor: isLoadingRepo ? "not-allowed" : "pointer",
              alignSelf: "flex-end",
            }}
          >
            {isLoadingRepo ? "Loading..." : "Load Repository"}
          </button>
        </form>

        {repoError && (
          <div style={{ marginTop: "12px", color: "#f87171", fontSize: "12px" }}>
            ❌ {repoError}
          </div>
        )}
      </section>

      {/* Grid: A. Repo Overview & B. Changed Files */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(360px, 1fr))", gap: "24px", marginBottom: "24px" }}>
        {/* A. Repository Overview */}
        <div style={{ background: "#0e1626", border: "1px solid #23324a", borderRadius: "12px", padding: "20px" }}>
          <div className="section-label" style={{ marginBottom: "12px" }}>A. REPOSITORY OVERVIEW</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "14px" }}>
            <div>
              <div style={{ color: "#8494ad", fontSize: "11px" }}>Repository</div>
              <div style={{ fontSize: "15px", fontWeight: 700, color: "#e8eef9" }}>
                {repoStatus?.repository_name || "—"}
              </div>
            </div>
            <div>
              <div style={{ color: "#8494ad", fontSize: "11px" }}>Current Git Branch</div>
              <div style={{ fontSize: "15px", fontWeight: 700, color: "#7c9cff" }}>
                🌿 {repoStatus?.branch || "—"}
              </div>
            </div>
            <div>
              <div style={{ color: "#8494ad", fontSize: "11px" }}>Supported Source Files</div>
              <div style={{ fontSize: "18px", fontWeight: 800, color: "#e8eef9" }}>
                {repoStatus?.total_supported_files ?? "—"}
              </div>
            </div>
            <div>
              <div style={{ color: "#8494ad", fontSize: "11px" }}>Dependency Edges</div>
              <div style={{ fontSize: "18px", fontWeight: 800, color: "#e8eef9" }}>
                {repoStatus?.total_graph_edges ?? "—"}
              </div>
            </div>
          </div>

          <div style={{ marginTop: "16px", padding: "12px", borderRadius: "8px", background: "#080d18", border: "1px solid #1a273e" }}>
            <div style={{ color: "#8494ad", fontSize: "11px", marginBottom: "4px" }}>Latest Git Commit</div>
            <div style={{ fontSize: "12px", fontWeight: 700, color: "#cbd8ff" }}>
              {repoStatus?.latest_commit?.message || "No commit message"}
            </div>
            <div style={{ display: "flex", gap: "12px", fontSize: "11px", color: "#8494ad", marginTop: "4px" }}>
              <span>Hash: {repoStatus?.latest_commit?.short_hash || "—"}</span>
              <span>Author: {repoStatus?.latest_commit?.author || "—"}</span>
            </div>
          </div>
        </div>

        {/* B. Changed Files Panel */}
        <div style={{ background: "#0e1626", border: "1px solid #23324a", borderRadius: "12px", padding: "20px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "12px" }}>
            <div className="section-label">B. WORKING TREE CHANGES</div>
            <span
              style={{
                fontSize: "11px",
                fontWeight: 700,
                background: repoStatus && repoStatus.detected_changes_count > 0 ? "#f59e0b22" : "#22c55e22",
                color: repoStatus && repoStatus.detected_changes_count > 0 ? "#f59e0b" : "#4adea0",
                padding: "3px 8px",
                borderRadius: "6px",
              }}
            >
              {repoStatus?.detected_changes_count ?? 0} files modified
            </span>
          </div>

          {repoStatus?.changes && repoStatus.changes.length > 0 ? (
            <div style={{ display: "flex", flexDirection: "column", gap: "8px", maxHeight: "210px", overflowY: "auto" }}>
              {repoStatus.changes.map((change) => {
                const isSelected = activeDiffFile === change.path;
                let badgeBg = "#3b2308";
                let badgeColor = "#f59e0b";
                if (change.status_category === "ADDED" || change.status_category === "UNTRACKED") {
                  badgeBg = "#0e2d1d";
                  badgeColor = "#4adea0";
                } else if (change.status_category === "DELETED") {
                  badgeBg = "#3b1111";
                  badgeColor = "#ef4444";
                }

                return (
                  <div
                    key={change.path}
                    onClick={() => {
                      setIsLoadingDiff(true);
                      setActiveDiffFile(change.path);
                    }}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      padding: "8px 12px",
                      borderRadius: "6px",
                      background: isSelected ? "#172744" : "#080d18",
                      border: isSelected ? "1px solid #3b82f6" : "1px solid #1a273e",
                      cursor: "pointer",
                      fontSize: "12px",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                      <span
                        style={{
                          fontSize: "10px",
                          fontWeight: 800,
                          padding: "2px 6px",
                          borderRadius: "4px",
                          background: badgeBg,
                          color: badgeColor,
                        }}
                      >
                        {change.status_category}
                      </span>
                      <span style={{ fontWeight: 600, color: "#e8eef9" }}>{change.path}</span>
                    </div>

                    <span style={{ fontSize: "11px", color: change.is_supported ? "#7c9cff" : "#ef4444" }}>
                      {change.is_supported ? "Supported" : "Unsupported"}
                    </span>
                  </div>
                );
              })}
            </div>
          ) : (
            <div style={{ padding: "30px 12px", textAlign: "center", color: "#8494ad", fontSize: "13px" }}>
              No modifications detected in working tree.
              <br />
              <span style={{ fontSize: "11px", color: "#64748b" }}>
                Make changes to repository files to analyze real-time impact.
              </span>
            </div>
          )}
        </div>
      </div>

      {/* C. Run Impact Analysis Bar */}
      <section
        style={{
          background: "linear-gradient(145deg, #131c30, #0a1122)",
          border: "1px solid #293b5a",
          borderRadius: "12px",
          padding: "20px 24px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "16px",
          marginBottom: "24px",
        }}
      >
        <div>
          <div className="section-label">C. MODEL INFERENCE TRIGGER</div>
          <h2 style={{ fontSize: "18px", fontWeight: 700, margin: "4px 0" }}>
            Execute Dynamic Change-Impact Prediction
          </h2>
          <p style={{ color: "#8494ad", fontSize: "12px", margin: 0 }}>
            Reconstructs dependency graph, extracts features, and passes active code modifications to the trained GraphSAGE encoder.
          </p>
        </div>

        <button
          onClick={handleRunAnalysis}
          disabled={isAnalyzing}
          style={{
            padding: "12px 28px",
            borderRadius: "10px",
            border: "none",
            background: isAnalyzing ? "#475569" : "linear-gradient(145deg, #3b82f6, #1d4ed8)",
            color: "#ffffff",
            fontWeight: 800,
            fontSize: "14px",
            cursor: isAnalyzing ? "not-allowed" : "pointer",
            boxShadow: isAnalyzing ? "none" : "0 4px 16px rgba(59, 130, 246, 0.4)",
            display: "flex",
            alignItems: "center",
            gap: "10px",
            transition: "all 0.2s ease",
          }}
        >
          {isAnalyzing ? "Running Neural Pipeline..." : "⚡ Analyze Change Impact"}
        </button>
      </section>

      {/* Analysis Error Alert */}
      {analysisError && (
        <div
          style={{
            marginBottom: "24px",
            padding: "16px 20px",
            borderRadius: "10px",
            border: "1px solid #ef4444",
            background: "#2b0d0d",
            color: "#fca5a5",
            fontSize: "13px",
          }}
        >
          <div style={{ fontWeight: 800, marginBottom: "4px" }}>
            ❌ Impact Analysis Could Not Run: {analysisError.error || "Inference Error"}
          </div>
          <div>{analysisError.message || JSON.stringify(analysisError)}</div>
          {analysisError.instructions && (
            <div style={{ marginTop: "8px", fontSize: "12px", color: "#fed7d7" }}>
              ℹ️ {analysisError.instructions}
            </div>
          )}
        </div>
      )}

      {/* D. Impact Ranking Panel & Graph Details */}
      <div style={{ display: "grid", gridTemplateColumns: "1.2fr 1fr", gap: "24px", marginBottom: "24px" }}>
        {/* D. Impact Ranking Table */}
        <div style={{ background: "#0e1626", border: "1px solid #23324a", borderRadius: "12px", padding: "20px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "14px" }}>
            <div>
              <div className="section-label">D. IMPACT RANKING RESULTS</div>
              <h3 style={{ fontSize: "16px", fontWeight: 700, margin: "2px 0" }}>
                Candidate Files Ranked by Predicted Impact
              </h3>
            </div>

            <div style={{ display: "flex", gap: "6px" }}>
              {[5, 10, 50].map((count) => (
                <button
                  key={count}
                  onClick={() => setDisplayCount(count)}
                  style={{
                    padding: "4px 10px",
                    borderRadius: "6px",
                    border: displayCount === count ? "1px solid #3b82f6" : "1px solid #23324a",
                    background: displayCount === count ? "#1d4ed8" : "#080d18",
                    color: "#e8eef9",
                    fontSize: "11px",
                    fontWeight: 700,
                    cursor: "pointer",
                  }}
                >
                  Top {count}
                </button>
              ))}
            </div>
          </div>

          <p style={{ color: "#8494ad", fontSize: "11px", marginBottom: "12px" }}>
            * Scores reflect model-generated dynamic impact likelihood; not confirmed breakage or calibrated probabilities.
          </p>

          {analysisResult?.rankings && analysisResult.rankings.length > 0 ? (
            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12px" }}>
                <thead>
                  <tr style={{ borderBottom: "1px solid #23324a", color: "#8494ad", textAlign: "left" }}>
                    <th style={{ padding: "8px 6px" }}>Rank</th>
                    <th style={{ padding: "8px 6px" }}>Candidate File</th>
                    <th style={{ padding: "8px 6px" }}>Impact Score</th>
                    <th style={{ padding: "8px 6px" }}>Tier</th>
                    <th style={{ padding: "8px 6px" }}>Relationship</th>
                    <th style={{ padding: "8px 6px" }}>Distance</th>
                  </tr>
                </thead>
                <tbody>
                  {analysisResult.rankings.slice(0, displayCount).map((item) => {
                    const isSelected = selectedCandidate?.file_path === item.file_path;
                    let tierColor = "#06b6d4";
                    if (item.tier === "HIGH") tierColor = "#ef4444";
                    else if (item.tier === "MEDIUM") tierColor = "#eab308";

                    return (
                      <tr
                        key={item.file_path}
                        onClick={() => {
                          setSelectedCandidate(item);
                          setSelectedNodeId(item.file_path);
                        }}
                        style={{
                          borderBottom: "1px solid #162238",
                          background: isSelected ? "#172744" : "transparent",
                          cursor: "pointer",
                          transition: "background 0.15s ease",
                        }}
                      >
                        <td style={{ padding: "10px 6px", fontWeight: 800 }}>#{item.rank}</td>
                        <td style={{ padding: "10px 6px", fontWeight: 700, color: "#cbd8ff" }}>
                          {item.file_path}
                        </td>
                        <td style={{ padding: "10px 6px", fontWeight: 800, color: tierColor }}>
                          {item.impact_score.toFixed(4)}
                        </td>
                        <td style={{ padding: "10px 6px" }}>
                          <span
                            style={{
                              padding: "2px 7px",
                              borderRadius: "4px",
                              fontSize: "10px",
                              fontWeight: 800,
                              background: `${tierColor}22`,
                              color: tierColor,
                            }}
                          >
                            {item.tier}
                          </span>
                        </td>
                        <td style={{ padding: "10px 6px", color: "#9ca3af" }}>{item.relationship}</td>
                        <td style={{ padding: "10px 6px", color: "#9ca3af" }}>
                          {item.graph_distance ? `${item.graph_distance} hop(s)` : "None"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ padding: "40px 12px", textAlign: "center", color: "#8494ad", fontSize: "13px" }}>
              {analysisResult ? "No candidate files scored." : "Click 'Analyze Change Impact' to run the trained model pipeline."}
            </div>
          )}
        </div>

        {/* Selected Candidate & Node Inspector */}
        <div style={{ background: "#0e1626", border: "1px solid #23324a", borderRadius: "12px", padding: "20px" }}>
          <div className="section-label" style={{ marginBottom: "10px" }}>NODE INSPECTOR & PATH EXPLANATION</div>

          {selectedNodeData ? (
            <div>
              <div style={{ fontSize: "16px", fontWeight: 700, color: "#e8eef9", wordBreak: "break-all" }}>
                {selectedNodeData.id}
              </div>
              <div style={{ fontSize: "11px", color: "#7c9cff", marginBottom: "14px" }}>
                Status: {selectedNodeData.status_style || "NORMAL"}
                {selectedNodeData.tier && ` (${selectedNodeData.tier} IMPACT)`}
              </div>

              {selectedCandidate && selectedCandidate.file_path === selectedNodeData.id && (
                <div style={{ padding: "12px", borderRadius: "8px", background: "#080d18", border: "1px solid #1a273e", marginBottom: "14px" }}>
                  <div style={{ fontSize: "11px", fontWeight: 700, color: "#8494ad", marginBottom: "4px" }}>
                    DEPENDENCY PATH TO CHANGED FILE:
                  </div>
                  <div style={{ fontSize: "12px", color: "#4adea0", fontWeight: 600 }}>
                    {selectedCandidate.dependency_path && selectedCandidate.dependency_path.length > 0 ? (
                      selectedCandidate.dependency_path.join(" ➔ ")
                    ) : (
                      "No direct dependency path (Unconnected in static imports)"
                    )}
                  </div>
                  <div style={{ fontSize: "10px", color: "#64748b", marginTop: "4px" }}>
                    Source changed file triggering score: {selectedCandidate.source_changed_file}
                  </div>
                </div>
              )}

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px" }}>
                <div style={{ padding: "8px 12px", background: "#080d18", borderRadius: "6px" }}>
                  <div style={{ fontSize: "10px", color: "#8494ad" }}>Fan-in (Dependents)</div>
                  <div style={{ fontSize: "14px", fontWeight: 700 }}>
                    {selectedNodeData.features?.fan_in ?? 0}
                  </div>
                </div>
                <div style={{ padding: "8px 12px", background: "#080d18", borderRadius: "6px" }}>
                  <div style={{ fontSize: "10px", color: "#8494ad" }}>Fan-out (Dependencies)</div>
                  <div style={{ fontSize: "14px", fontWeight: 700 }}>
                    {selectedNodeData.features?.fan_out ?? 0}
                  </div>
                </div>
                <div style={{ padding: "8px 12px", background: "#080d18", borderRadius: "6px" }}>
                  <div style={{ fontSize: "10px", color: "#8494ad" }}>Lines of Code (LOC)</div>
                  <div style={{ fontSize: "14px", fontWeight: 700 }}>
                    {selectedNodeData.features?.lines_of_code ?? selectedNodeData.loc ?? 0}
                  </div>
                </div>
                <div style={{ padding: "8px 12px", background: "#080d18", borderRadius: "6px" }}>
                  <div style={{ fontSize: "10px", color: "#8494ad" }}>Complexity</div>
                  <div style={{ fontSize: "14px", fontWeight: 700 }}>
                    {selectedNodeData.features?.cyclomatic_complexity ?? selectedNodeData.complexity ?? 1}
                  </div>
                </div>
                <div style={{ padding: "8px 12px", background: "#080d18", borderRadius: "6px" }}>
                  <div style={{ fontSize: "10px", color: "#8494ad" }}>Commit Change Freq</div>
                  <div style={{ fontSize: "14px", fontWeight: 700 }}>
                    {selectedNodeData.features?.change_frequency ?? 0}
                  </div>
                </div>
                <div style={{ padding: "8px 12px", background: "#080d18", borderRadius: "6px" }}>
                  <div style={{ fontSize: "10px", color: "#8494ad" }}>Co-change Breadth</div>
                  <div style={{ fontSize: "14px", fontWeight: 700 }}>
                    {selectedNodeData.features?.co_change_breadth ?? 0}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div style={{ padding: "30px 12px", textAlign: "center", color: "#8494ad", fontSize: "12px" }}>
              Click any node in the graph or table to view features and dependency paths.
            </div>
          )}
        </div>
      </div>

      {/* E. Dependency Graph Visualization */}
      <section style={{ background: "#0e1626", border: "1px solid #23324a", borderRadius: "12px", padding: "20px", marginBottom: "24px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "14px", flexWrap: "wrap", gap: "10px" }}>
          <div>
            <div className="section-label">E. INTERACTIVE DEPENDENCY GRAPH</div>
            <h3 style={{ fontSize: "16px", fontWeight: 700, margin: "2px 0" }}>
              Codebase Architecture & Neural Impact Diffusion
            </h3>
          </div>

          {/* Visual Legend */}
          <div style={{ display: "flex", gap: "14px", fontSize: "11px", alignItems: "center", flexWrap: "wrap" }}>
            <span style={{ display: "flex", alignItems: "center", gap: "5px" }}>
              <span style={{ width: "10px", height: "10px", borderRadius: "3px", background: "#f59e0b" }} /> Modified File
            </span>
            <span style={{ display: "flex", alignItems: "center", gap: "5px" }}>
              <span style={{ width: "10px", height: "10px", borderRadius: "3px", background: "#ef4444" }} /> High Impact
            </span>
            <span style={{ display: "flex", alignItems: "center", gap: "5px" }}>
              <span style={{ width: "10px", height: "10px", borderRadius: "3px", background: "#eab308" }} /> Medium Impact
            </span>
            <span style={{ display: "flex", alignItems: "center", gap: "5px" }}>
              <span style={{ width: "10px", height: "10px", borderRadius: "3px", background: "#06b6d4" }} /> Low Impact
            </span>
            <span style={{ display: "flex", alignItems: "center", gap: "5px" }}>
              <span style={{ width: "10px", height: "10px", borderRadius: "3px", background: "#2b3b55" }} /> Normal
            </span>
          </div>
        </div>

        <ImpactGraph
          rawNodes={analysisResult?.decorated_graph?.nodes || defaultGraph.nodes}
          rawEdges={analysisResult?.decorated_graph?.edges || defaultGraph.edges}
          highlightedPath={selectedCandidate?.dependency_path || []}
          selectedNodeId={selectedNodeId}
          onSelectNode={(nodeId) => {
            setSelectedNodeId(nodeId);
            const foundCandidate = analysisResult?.rankings?.find((r) => r.file_path === nodeId);
            if (foundCandidate) {
              setSelectedCandidate(foundCandidate);
            }
          }}
        />
      </section>

      {/* F. Working Tree Diff Viewer */}
      <section style={{ background: "#0e1626", border: "1px solid #23324a", borderRadius: "12px", padding: "20px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "12px" }}>
          <div>
            <div className="section-label">F. WORKING TREE INSPECTION & DIFF</div>
            <h3 style={{ fontSize: "15px", fontWeight: 700, margin: "2px 0" }}>
              File Modification Preview: {activeDiffFile || "None"}
            </h3>
          </div>
        </div>

        {activeDiffFile ? (
          <pre
            style={{
              padding: "16px",
              background: "#080d18",
              border: "1px solid #1a273e",
              borderRadius: "8px",
              color: "#e8eef9",
              fontSize: "12px",
              fontFamily: "monospace",
              maxHeight: "300px",
              overflowY: "auto",
              whiteSpace: "pre-wrap",
            }}
          >
            {isLoadingDiff ? "Loading file diff..." : diffContent}
          </pre>
        ) : (
          <div style={{ padding: "20px", color: "#8494ad", fontSize: "12px" }}>
            Select a changed file to view its git diff.
          </div>
        )}
      </section>
    </main>
  );
}
