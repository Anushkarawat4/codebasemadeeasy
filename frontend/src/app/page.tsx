"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import AnalysisNav from "@/components/AnalysisNav";

type Block = {
  name: string;
  type: string;
  line: number;
  end_line: number;
  cyclomatic_complexity: number;
  complexity_rank: string;
};

type MetricFile = {
  file: string;
  raw: {
    loc: number;
    lloc: number;
    sloc: number;
    comments: number;
    blank: number;
  };
  complexity: { blocks: Block[] };
  halstead: {
    volume: number;
    difficulty: number;
    effort: number;
    estimated_bugs: number;
  };
  maintainability: {
    index: number;
    rank: string;
    interpretation: string;
  };
};

type MetricsReport = {
  repository: string;
  files_analyzed: number;
  files_with_errors: number;
  files: MetricFile[];
  errors: unknown[];
};

const number = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);

export default function Home() {
  const [report, setReport] = useState<MetricsReport | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/static_metrics.json")
      .then((response) => {
        if (!response.ok) throw new Error("Could not load static_metrics.json");
        return response.json();
      })
      .then((data: MetricsReport) => setReport(data))
      .catch((err: Error) => setError(err.message));
  }, []);

  const summary = useMemo(() => {
    if (!report) return null;

    const files = report.files ?? [];
    const blocks = files.flatMap((file) =>
      (file.complexity?.blocks ?? []).map((block) => ({
        ...block,
        file: file.file,
      }))
    );

    const allComplexities = blocks.map(
      (block) => block.cyclomatic_complexity
    );

    const averageComplexity = allComplexities.length
      ? allComplexities.reduce((sum, value) => sum + value, 0) /
        allComplexities.length
      : 0;

    const totalLoc = files.reduce((sum, file) => sum + file.raw.loc, 0);
    const totalSloc = files.reduce((sum, file) => sum + file.raw.sloc, 0);
    const totalLloc = files.reduce((sum, file) => sum + file.raw.lloc, 0);
    const totalComments = files.reduce(
      (sum, file) => sum + file.raw.comments,
      0
    );

    const averageMI = files.length
      ? files.reduce((sum, file) => sum + file.maintainability.index, 0) /
        files.length
      : 0;

    const highestComplexity = [...blocks].sort(
      (a, b) => b.cyclomatic_complexity - a.cyclomatic_complexity
    );

    const lowestMI = [...files].sort(
      (a, b) => a.maintainability.index - b.maintainability.index
    );

    const rankCounts = blocks.reduce<Record<string, number>>((counts, block) => {
      counts[block.complexity_rank] =
        (counts[block.complexity_rank] ?? 0) + 1;
      return counts;
    }, {});

    return {
      files,
      blocks,
      totalLoc,
      totalSloc,
      totalLloc,
      totalComments,
      averageComplexity,
      averageMI,
      highestComplexity,
      lowestMI,
      rankCounts,
    };
  }, [report]);

  if (error) {
    return (
      <main className="dashboard-page">
        <AnalysisNav />
        <div className="dashboard-error">
          <h2>Could not load metrics</h2>
          <p>{error}</p>
          <p>Confirm that frontend/public/static_metrics.json exists.</p>
        </div>
      </main>
    );
  }

  if (!report || !summary) {
    return (
      <main className="dashboard-page">
        <AnalysisNav />
        <div className="dashboard-loading">Loading static analysis…</div>
      </main>
    );
  }

  const complexityCount = summary.blocks.length;

  return (
    <main className="dashboard-page">
      <header className="dashboard-heading">
        <div>
          <div className="section-label">CODEBASE INTELLIGENCE</div>
          <h1>Repository Overview</h1>
          <p>
            Static-analysis results for{" "}
            <strong>{report.repository}</strong>
          </p>
        </div>

        <div className="report-status">
          <span className="green-dot" />
          {report.files_with_errors === 0
            ? "Analysis completed"
            : `${report.files_with_errors} files with errors`}
        </div>
      </header>

      <AnalysisNav />

      <section className="stat-grid">
        <StatCard
          label="Files analyzed"
          value={report.files_analyzed}
          detail={`${report.files_with_errors} files with errors`}
        />
        <StatCard
          label="Lines of code"
          value={number(summary.totalLoc)}
          detail={`${number(summary.totalSloc)} source lines`}
        />
        <StatCard
          label="Logical lines"
          value={number(summary.totalLloc)}
          detail={`${number(summary.totalComments)} comments`}
        />
        <StatCard
          label="Analyzed blocks"
          value={complexityCount}
          detail="Functions, methods and classes"
        />
        <StatCard
          label="Average complexity"
          value={number(summary.averageComplexity)}
          detail="Across reported complexity blocks"
        />
        <StatCard
          label="Average maintainability"
          value={number(summary.averageMI)}
          detail="Mean of file-level MI scores"
        />
      </section>

      <section className="dashboard-grid">
        <div className="dashboard-card">
          <div className="card-heading">
            <div>
              <h2>Complexity distribution</h2>
              <p>Radon complexity ranks for analyzed blocks</p>
            </div>
          </div>

          {Object.keys(summary.rankCounts).length === 0 ? (
            <p className="muted">No complexity blocks were reported.</p>
          ) : (
            <div className="distribution-list">
              {Object.entries(summary.rankCounts)
                .sort(([a], [b]) => a.localeCompare(b))
                .map(([rank, count]) => (
                  <div className="distribution-row" key={rank}>
                    <span className={`rank-badge rank-${rank}`}>{rank}</span>
                    <div className="distribution-track">
                      <div
                        className="distribution-fill"
                        style={{
                          width: `${(count / complexityCount) * 100}%`,
                        }}
                      />
                    </div>
                    <strong>{count}</strong>
                  </div>
                ))}
            </div>
          )}

          <p className="chart-note">
            Ranks classify cyclomatic complexity; they are not defect
            probabilities.
          </p>
        </div>

        <div className="dashboard-card">
          <div className="card-heading">
            <div>
              <h2>Maintainability by file</h2>
              <p>Radon Maintainability Index, higher values indicate better
                scores under this formula</p>
            </div>
          </div>

          <div className="file-score-list">
            {summary.files.map((file) => (
              <div className="file-score-row" key={file.file}>
                <div className="file-score-name" title={file.file}>
                  {file.file}
                </div>
                <div className="file-score-track">
                  <div
                    className="file-score-fill"
                    style={{
                      width: `${Math.max(
                        0,
                        Math.min(100, file.maintainability.index)
                      )}%`,
                    }}
                  />
                </div>
                <strong>{number(file.maintainability.index)}</strong>
              </div>
            ))}
          </div>
        </div>

        <div className="dashboard-card">
          <div className="card-heading">
            <div>
              <h2>Most complex blocks</h2>
              <p>Highest reported cyclomatic complexity first</p>
            </div>
            <Link href="/metrics" className="text-link">
              View all →
            </Link>
          </div>

          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Block</th>
                  <th>File</th>
                  <th>Complexity</th>
                  <th>Rank</th>
                </tr>
              </thead>
              <tbody>
                {summary.highestComplexity.slice(0, 6).map((block, index) => (
                  <tr key={`${block.file}-${block.name}-${block.line}-${index}`}>
                    <td>{block.name}</td>
                    <td className="table-muted">{block.file}</td>
                    <td>{block.cyclomatic_complexity}</td>
                    <td>
                      <span className={`rank-badge rank-${block.complexity_rank}`}>
                        {block.complexity_rank}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="dashboard-card">
          <div className="card-heading">
            <div>
              <h2>Files to review first</h2>
              <p>Lowest file-level Maintainability Index first</p>
            </div>
            <Link href="/metrics" className="text-link">
              Explore metrics →
            </Link>
          </div>

          <div className="file-review-list">
            {summary.lowestMI.slice(0, 6).map((file) => (
              <div className="file-review-row" key={file.file}>
                <div className="file-review-icon">PY</div>
                <div className="file-review-info">
                  <strong>{file.file}</strong>
                  <span>
                    {file.raw.loc} LOC · {file.complexity.blocks.length} blocks
                  </span>
                </div>
                <div className="file-review-score">
                  <strong>{number(file.maintainability.index)}</strong>
                  <span>MI</span>
                </div>
              </div>
            ))}
          </div>

          <p className="chart-note">
            MI is a heuristic indicator. Small or simple files may receive
            100 scores; that does not guarantee defect-free code.
          </p>
        </div>
      </section>

      <footer className="dashboard-footer">
        Source: Radon static metrics · Schema v{report ? "1" : "—"}
      </footer>
    </main>
  );
}

function StatCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: string | number;
  detail: string;
}) {
  return (
    <div className="stat-card">
      <span className="stat-label">{label}</span>
      <strong className="stat-value">{value}</strong>
      <span className="stat-detail">{detail}</span>
    </div>
  );
}