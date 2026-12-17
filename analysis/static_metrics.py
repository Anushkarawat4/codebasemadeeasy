
import json
from pathlib import Path

from radon.complexity import cc_visit, cc_rank
from radon.metrics import h_visit, mi_visit
from radon.raw import analyze


def analyze_file(file_path, repository_root=None):
    """Calculate standardized static metrics for one Python file."""
    path = Path(file_path)
    source = path.read_text(encoding="utf-8")

    raw = analyze(source)
    complexity_blocks = cc_visit(source)
    halstead = h_visit(source)
    maintainability = mi_visit(source, True)

    symbols = []

    for block in complexity_blocks:
        symbols.append({
            "name": block.name,
            "type": (
                "class" if block.__class__.__name__ == "Class"
                else "function_or_method"
            ),
            "line": block.lineno,
            "end_line": block.endline,
            "cyclomatic_complexity": block.complexity,
            "complexity_rank": cc_rank(block.complexity),
        })

    halstead_total = halstead.total

    if repository_root:
        try:
            display_path = path.resolve().relative_to(
                Path(repository_root).resolve()
            ).as_posix()
        except ValueError:
            display_path = path.as_posix()
    else:
        display_path = path.as_posix()

    return {
        "file": display_path,
        "metrics_source": "Radon",
        "raw": {
            "loc": raw.loc,
            "lloc": raw.lloc,
            "sloc": raw.sloc,
            "comments": raw.comments,
            "single_comments": raw.single_comments,
            "multiline_strings": raw.multi,
            "blank": raw.blank,
        },
        "complexity": {
            "blocks": symbols,
        },
        "halstead": {
            "distinct_operators": halstead_total.h1,
            "distinct_operands": halstead_total.h2,
            "total_operators": halstead_total.N1,
            "total_operands": halstead_total.N2,
            "vocabulary": halstead_total.vocabulary,
            "length": halstead_total.length,
            "volume": halstead_total.volume,
            "difficulty": halstead_total.difficulty,
            "effort": halstead_total.effort,
            "estimated_time_seconds": halstead_total.time,
            "estimated_bugs": halstead_total.bugs,
            "functions": [
                {
                    "name": name,
                    "volume": metrics.volume,
                    "difficulty": metrics.difficulty,
                    "effort": metrics.effort,
                    "total_operators": metrics.N1,
                    "total_operands": metrics.N2,
                }
                for name, metrics in halstead.functions
            ],
        },
        "maintainability": {
            "index": maintainability,
            "rank": (
                "A" if maintainability >= 20
                else "B" if maintainability >= 10
                else "C"
            ),
            "interpretation": (
                "Radon Maintainability Index; "
                "a heuristic indicator, not a defect probability"
            ),
        },
    }


def analyze_repository(repository_path, output_path=None):
    """Analyze Python files and optionally export a JSON report."""
    root = Path(repository_path).resolve()
    files = sorted(root.rglob("*.py"))

    results = []
    errors = []

    excluded_parts = {
        ".git", ".venv", "venv", "__pycache__", "node_modules"
    }

    for file_path in files:
        if excluded_parts.intersection(file_path.parts):
            continue

        try:
            results.append(
                analyze_file(file_path, repository_root=root)
            )
        except (SyntaxError, UnicodeDecodeError, OSError) as exc:
            errors.append({
                "file": file_path.relative_to(root).as_posix(),
                "error_type": type(exc).__name__,
                "message": str(exc),
            })

    report = {
        "schema_version": 1,
        "repository": root.name,
        "files_analyzed": len(results),
        "files_with_errors": len(errors),
        "files": results,
        "errors": errors,
    }

    if output_path:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate a Radon-based static metrics report."
    )
    parser.add_argument("repository", help="Path to a Python repository")
    parser.add_argument(
        "--output",
        default="reports/static_metrics.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    report = analyze_repository(args.repository, args.output)

    print(f"Files analyzed: {report['files_analyzed']}")
    print(f"Files with errors: {report['files_with_errors']}")
    print(f"Report saved to: {args.output}")
