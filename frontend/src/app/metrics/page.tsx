"use client";

import { useEffect, useMemo, useState } from "react";
import AnalysisNav from "@/components/AnalysisNav";

type Block = {
  name: string;
  type: string;
  line: number;
  end_line: number;
  cyclomatic_complexity: number;
  complexity_rank: string;
};

type HalsteadFunction = {
  name: string;
  volume: number;
  difficulty: number;
  effort: number;
  total_operators: number;
  total_operands: number;
};

type MetricFile = {
  file: string;
  metrics_source: string;
  raw: {
    loc: number;
    lloc: number;
    sloc: number;
    comments: number;
    single_comments: number;
    multiline_strings: number;
    blank: number;
  };
  complexity: { blocks: Block[] };
  halstead: {
    distinct_operators: number;
    distinct_operands: number;
    total_operators: number;
    total_operands: number;
    vocabulary: number;
    length: number;
    volume: number;
    difficulty: number;
    effort: number;
    estimated_time_seconds: number;
    estimated_bugs: number;
    functions: HalsteadFunction[];
  };
  maintainability: {
    index: number;
    rank: string;
    interpretation: string;
  };
};

type Report = {
  repository: string;
  files_analyzed: number;
  files_with_errors: number;
  files: MetricFile[];
};

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 }).format(value);

export default function MetricsPage() {
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [selectedFile, setSelectedFile] = useState("");
  const [view, setView] = useState<"files" | "blocks" | "halstead">("files");

  useEffect(() => {
    fetch("/static_metrics.json")
      .then((response) => {
        if (!response.ok) throw new Error("Could not load static_metrics.json");
        return response.json();
      })
      .then((data: Report) => {
        setReport(data);
        setSelectedFile(data.files?.[0]?.file ?? "");
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  const files = report?.files ?? [];

  const filteredFiles = useMemo(() => {
    const term = query.toLowerCase().trim();
    return files.filter((file) => file.file.toLowerCase().includes(term));
  }, [files, query]);

  const selected = files.find((file) => file.file === selectedFile);

  const blocks = useMemo(
    () =>
      files.flatMap((file) =>
        (file.complexity?.blocks ?? []).map((block) => ({
          ...block,
          file: file.file,
        }))
      ),
    [files]
  );

  const filteredBlocks = useMemo(() => {
    const term = query.toLowerCase().trim();
    return blocks.filter(
      (block) =>
        block.name.toLowerCase().includes(term) ||
        block.file.toLowerCase().includes(term)
    );
  }, [blocks, query]);

  if (error) {
    return (
      <main className="dashboard-page">
        <AnalysisNav />
        <div className="dashboard-error">
          <h2>Could not load metrics</h2>
          <p>{error}</p>
          <p>Check frontend/public/static_metrics.json.</p>
        </div>
      </main>
    );
  }

  if (!report) {
    return (
      <main className="dashboard-page">
        <AnalysisNav />
        <div className="dashboard-loading">Loading metrics explorer…</div>
      </main>
    );
  }

  return (
    <main className="dashboard-page">
      <header className="dashboard-heading">
        <div>
          <div className="section-label">CODE QUALITY</div>
          <h1>Metrics Explorer</h1>
          <p>
            File-level and block-level metrics for{" "}
            <strong>{report.repository}</strong>
          </p>
        </div>
      </header>

      <AnalysisNav />

      <section className="metrics-toolbar">
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search file or function name…"
          aria-label="Search metrics"
        />

        <div className="metrics-tabs">
          <button
            className={view === "files" ? "active" : ""}
            onClick={() => setView("files")}
          >
            File metrics
          </button>
          <button
            className={view === "blocks" ? "active" : ""}
            onClick={() => setView("blocks")}
          >
            Complexity blocks
          </button>
          <button
            className={view === "halstead" ? "active" : ""}
            onClick={() => setView("halstead")}
          >
            Halstead metrics
          </button>
        </div>
      </section>

      {view === "files" && (
        <section className="metrics-layout">
          <div className="dashboard-card metrics-list-card">
            <div className="card-heading">
              <div>
                <h2>Analyzed files</h2>
                <p>{filteredFiles.length} matching files</p>
              </div>
            </div>

            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>File</th>
                    <th>LOC</th>
                    <th>CC blocks</th>
                    <th>MI</th>
                    <th>Rank</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredFiles.map((file) => (
                    <tr
                      key={file.file}
                      className={
                        selectedFile === file.file ? "selected-row" : ""
                      }
                      onClick={() => setSelectedFile(file.file)}
                    >
                      <td>{file.file}</td>
                      <td>{file.raw.loc}</td>
                      <td>{file.complexity.blocks.length}</td>
                      <td>{fmt(file.maintainability.index)}</td>
                      <td>
                        <span
                          className={`rank-badge rank-${file.maintainability.rank}`}
                        >
                          {file.maintainability.rank}
                        </span>
                      </td>
                    </tr>
                  ))}
                  {filteredFiles.length === 0 && (
                    <tr>
                      <td colSpan={5}>No matching files.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {selected && (
            <div className="dashboard-card metric-detail-card">
              <div className="card-heading">
                <div>
                  <div className="section-label">SELECTED FILE</div>
                  <h2>{selected.file}</h2>
                  <p>Metric source: {selected.metrics_source}</p>
                </div>
              </div>

              <MetricSection title="Raw metrics">
                <MetricItem label="LOC" value={selected.raw.loc} />
                <MetricItem label="LLOC" value={selected.raw.lloc} />
                <MetricItem label="SLOC" value={selected.raw.sloc} />
                <MetricItem label="Comments" value={selected.raw.comments} />
                <MetricItem
                  label="Single-line comments"
                  value={selected.raw.single_comments}
                />
                <MetricItem
                  label="Multiline strings"
                  value={selected.raw.multiline_strings}
                />
                <MetricItem label="Blank lines" value={selected.raw.blank} />
              </MetricSection>

              <MetricSection title="Maintainability">
                <MetricItem
                  label="Maintainability Index"
                  value={fmt(selected.maintainability.index)}
                />
                <MetricItem
                  label="Rank"
                  value={selected.maintainability.rank}
                />
              </MetricSection>

              <MetricSection title="Halstead">
                <MetricItem
                  label="Distinct operators"
                  value={selected.halstead.distinct_operators}
                />
                <MetricItem
                  label="Distinct operands"
                  value={selected.halstead.distinct_operands}
                />
                <MetricItem
                  label="Vocabulary"
                  value={selected.halstead.vocabulary}
                />
                <MetricItem
                  label="Length"
                  value={selected.halstead.length}
                />
                <MetricItem
                  label="Volume"
                  value={fmt(selected.halstead.volume)}
                />
                <MetricItem
                  label="Difficulty"
                  value={fmt(selected.halstead.difficulty)}
                />
                <MetricItem
                  label="Effort"
                  value={fmt(selected.halstead.effort)}
                />
                <MetricItem
                  label="Estimated time (seconds)"
                  value={fmt(selected.halstead.estimated_time_seconds)}
                />
                <MetricItem
                  label="Estimated bugs"
                  value={fmt(selected.halstead.estimated_bugs)}
                />
              </MetricSection>

              <p className="chart-note">
                Halstead effort, time and estimated bugs are formula-derived
                estimates, not observed execution measurements.
              </p>
            </div>
          )}
        </section>
      )}

      {view === "blocks" && (
        <section className="dashboard-card">
          <div className="card-heading">
            <div>
              <h2>Complexity blocks</h2>
              <p>
                {filteredBlocks.length} matching blocks · ordered as in the
                report
              </p>
            </div>
          </div>

          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Block</th>
                  <th>Type</th>
                  <th>File</th>
                  <th>Start line</th>
                  <th>End line</th>
                  <th>Cyclomatic complexity</th>
                  <th>Rank</th>
                </tr>
              </thead>
              <tbody>
                {filteredBlocks.map((block, index) => (
                  <tr key={`${block.file}-${block.name}-${block.line}-${index}`}>
                    <td>{block.name}</td>
                    <td>{block.type}</td>
                    <td>{block.file}</td>
                    <td>{block.line}</td>
                    <td>{block.end_line}</td>
                    <td>{block.cyclomatic_complexity}</td>
                    <td>
                      <span className={`rank-badge rank-${block.complexity_rank}`}>
                        {block.complexity_rank}
                      </span>
                    </td>
                  </tr>
                ))}
                {filteredBlocks.length === 0 && (
                  <tr>
                    <td colSpan={7}>No matching complexity blocks.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {view === "halstead" && (
        <section className="dashboard-card">
          <div className="card-heading">
            <div>
              <h2>Halstead metrics by file</h2>
              <p>Values are taken directly from the Radon report.</p>
            </div>
          </div>

          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>File</th>
                  <th>Vocabulary</th>
                  <th>Length</th>
                  <th>Volume</th>
                  <th>Difficulty</th>
                  <th>Effort</th>
                  <th>Est. time (s)</th>
                  <th>Est. bugs</th>
                </tr>
              </thead>
              <tbody>
                {filteredFiles.map((file) => (
                  <tr key={file.file}>
                    <td>{file.file}</td>
                    <td>{file.halstead.vocabulary}</td>
                    <td>{file.halstead.length}</td>
                    <td>{fmt(file.halstead.volume)}</td>
                    <td>{fmt(file.halstead.difficulty)}</td>
                    <td>{fmt(file.halstead.effort)}</td>
                    <td>{fmt(file.halstead.estimated_time_seconds)}</td>
                    <td>{fmt(file.halstead.estimated_bugs)}</td>
                  </tr>
                ))}
                {filteredFiles.length === 0 && (
                  <tr>
                    <td colSpan={8}>No matching files.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <p className="chart-note">
            Estimated bugs and time are mathematical estimates. They should
            not be interpreted as measured defects or actual execution time.
          </p>
        </section>
      )}

      <footer className="dashboard-footer">
        {report.files_analyzed} files analyzed · {report.files_with_errors} files
        with errors
      </footer>
    </main>
  );
}

function MetricSection({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="metric-section">
      <h3>{title}</h3>
      <div className="metric-detail-grid">{children}</div>
    </section>
  );
}

function MetricItem({
  label,
  value,
}: {
  label: string;
  value: string | number;
}) {
  return (
    <div className="metric-detail-item">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}