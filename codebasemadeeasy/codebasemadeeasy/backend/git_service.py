"""
Git service for inspecting repository status, branch, commits, and working tree changes.
Read-only: does not modify, commit, reset, or stash repository state.
"""

import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

DEFAULT_EXCLUDED_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    "__pycache__",
    "vendor",
    ".idea",
    ".vscode",
    ".next",
    "target",
    "bin",
    "obj",
}

SUPPORTED_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".jsx": "javascript",
    ".tsx": "typescript",
    ".java": "java",
}


def run_git(repository_path: Path, *args: str) -> str:
    """Run a git command in the repository path safely."""
    path = Path(repository_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    result = subprocess.run(
        ["git", *args],
        cwd=path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Git command failed: git {' '.join(args)}\n{result.stderr.strip()}"
        )

    return result.stdout.strip()


def is_git_repository(repository_path: Path) -> bool:
    """Check if the given path is a valid git work tree."""
    try:
        output = run_git(repository_path, "rev-parse", "--is-inside-work-tree")
        return output.lower() == "true"
    except Exception:
        return False


def get_repository_root(repository_path: Path) -> Path:
    """Get the absolute root path of the git repository."""
    output = run_git(repository_path, "rev-parse", "--show-toplevel")
    return Path(output).resolve()


def get_current_branch(repository_path: Path) -> str:
    """Get the current branch name or detached HEAD description."""
    try:
        branch = run_git(repository_path, "branch", "--show-current")
        if branch:
            return branch
        # In detached HEAD state, show short commit
        return run_git(repository_path, "rev-parse", "--short", "HEAD")
    except Exception:
        return "unknown"


def get_latest_commit_info(repository_path: Path) -> Dict[str, str]:
    """Get details of the latest commit on the current branch."""
    try:
        output = run_git(
            repository_path,
            "log",
            "-1",
            "--format=%H%x09%h%x09%an%x09%ae%x09%aI%x09%s",
        )
        if not output:
            return {
                "hash": "initial",
                "short_hash": "initial",
                "author": "None",
                "email": "None",
                "date": "",
                "message": "Initial repository state (no commits yet)",
            }
        parts = output.split("\t", 5)
        return {
            "hash": parts[0] if len(parts) > 0 else "",
            "short_hash": parts[1] if len(parts) > 1 else "",
            "author": parts[2] if len(parts) > 2 else "",
            "email": parts[3] if len(parts) > 3 else "",
            "date": parts[4] if len(parts) > 4 else "",
            "message": parts[5] if len(parts) > 5 else "",
        }
    except Exception as exc:
        return {
            "hash": "",
            "short_hash": "",
            "author": "",
            "email": "",
            "date": "",
            "message": f"Could not retrieve commit: {exc}",
        }


def detect_working_tree_changes(
    repository_path: Path, excluded_dirs: Optional[Set[str]] = None
) -> List[Dict[str, Any]]:
    """
    Detect working tree changes including modified, added, deleted, renamed,
    and untracked files using git status --porcelain.
    Preserves column formatting: [0] = staged status, [1] = unstaged status.
    """
    if excluded_dirs is None:
        excluded_dirs = DEFAULT_EXCLUDED_DIRS

    path = Path(repository_path).resolve()
    result = subprocess.run(
        ["git", "status", "--porcelain=v1", "-uall"],
        cwd=path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        return []

    changes: List[Dict[str, Any]] = []

    for line in result.stdout.splitlines():
        if not line or len(line) < 3:
            continue

        index_status = line[0]
        worktree_status = line[1]
        path_part = line[2:].strip()

        # Check for renames: "old_path -> new_path"
        old_path = None
        if " -> " in path_part:
            parts = path_part.split(" -> ")
            old_path = parts[0].strip().strip('"').replace("\\", "/")
            file_path = parts[1].strip().strip('"').replace("\\", "/")
        else:
            file_path = path_part.strip('"').replace("\\", "/")

        # Check directory exclusion
        parts_set = set(Path(file_path).parts)
        if parts_set.intersection(excluded_dirs):
            continue

        # Classify status
        status_category = "MODIFIED"
        status_letter = "M"

        if index_status == "?" and worktree_status == "?":
            status_category = "UNTRACKED"
            status_letter = "A"
        elif "A" in (index_status, worktree_status):
            status_category = "ADDED"
            status_letter = "A"
        elif "D" in (index_status, worktree_status):
            status_category = "DELETED"
            status_letter = "D"
        elif "R" in (index_status, worktree_status):
            status_category = "RENAMED"
            status_letter = "R"
        elif "M" in (index_status, worktree_status):
            status_category = "MODIFIED"
            status_letter = "M"

        is_staged = index_status not in (" ", "?")
        is_unstaged = worktree_status not in (" ", "?")

        # Detect language
        ext = Path(file_path).suffix.lower()
        language = SUPPORTED_EXTENSIONS.get(ext, "unsupported")

        changes.append({
            "path": file_path,
            "old_path": old_path,
            "status": status_letter,
            "status_category": status_category,
            "is_staged": is_staged,
            "is_unstaged": is_unstaged,
            "language": language,
            "is_supported": language == "python",
        })

    return changes


def get_file_diff(repository_path: Path, relative_file_path: str) -> str:
    """Get the working tree git diff for a specific file relative to HEAD."""
    try:
        full_path = (Path(repository_path) / relative_file_path).resolve()
        if full_path.exists():
            diff = run_git(repository_path, "diff", "HEAD", "--", relative_file_path)
            if diff:
                return diff
            try:
                content = full_path.read_text(encoding="utf-8", errors="replace")
                lines = content.splitlines()
                header = [
                    f"--- /dev/null",
                    f"+++ b/{relative_file_path}",
                    f"@@ -0,0 +1,{len(lines)} @@",
                ]
                return "\n".join(header + [f"+{line}" for line in lines])
            except Exception:
                return ""
        else:
            return run_git(repository_path, "diff", "HEAD", "--", relative_file_path)
    except Exception as exc:
        return f"# Error retrieving diff: {exc}"


def scan_source_files(
    repository_path: Path, excluded_dirs: Optional[Set[str]] = None
) -> List[Dict[str, Any]]:
    """Scan all supported source code files in the repository, respecting exclusions."""
    if excluded_dirs is None:
        excluded_dirs = DEFAULT_EXCLUDED_DIRS

    root = Path(repository_path).resolve()
    files: List[Dict[str, Any]] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        rel_path = path.relative_to(root).as_posix()
        parts = set(Path(rel_path).parts)
        if parts.intersection(excluded_dirs):
            continue

        ext = path.suffix.lower()
        if ext in SUPPORTED_EXTENSIONS:
            language = SUPPORTED_EXTENSIONS[ext]
            try:
                size = path.stat().st_size
            except OSError:
                size = 0

            files.append({
                "path": rel_path,
                "language": language,
                "is_supported": language == "python",
                "size_bytes": size,
            })

    files.sort(key=lambda x: x["path"])
    return files


def get_commit_history_for_files(
    repository_path: Path, max_commits: int = 100
) -> Tuple[Dict[str, int], Dict[str, Set[str]], Dict[Tuple[str, str], int]]:
    """
    Extract file change frequency, co-change breadth, and pairwise co-change frequency
    from Git commit history in a single fast git log call.
    """
    change_frequency: Dict[str, int] = {}
    co_change_sets: Dict[str, Set[str]] = {}
    pair_co_changes: Dict[Tuple[str, str], int] = {}

    try:
        raw_log = run_git(
            repository_path, "log", f"-{max_commits}", "--name-only", "--format=COMMIT:%H"
        )
    except Exception:
        return change_frequency, co_change_sets, pair_co_changes

    current_commit_files: List[str] = []

    def process_commit(files: List[str]):
        filtered = [
            f for f in files
            if not set(Path(f).parts).intersection(DEFAULT_EXCLUDED_DIRS)
        ]
        for f in filtered:
            change_frequency[f] = change_frequency.get(f, 0) + 1
            if f not in co_change_sets:
                co_change_sets[f] = set()

        for i in range(len(filtered)):
            f1 = filtered[i]
            for j in range(i + 1, len(filtered)):
                f2 = filtered[j]
                co_change_sets[f1].add(f2)
                co_change_sets[f2].add(f1)
                pair_key = (min(f1, f2), max(f1, f2))
                pair_co_changes[pair_key] = pair_co_changes.get(pair_key, 0) + 1

    for line in raw_log.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("COMMIT:"):
            if current_commit_files:
                process_commit(current_commit_files)
                current_commit_files = []
        else:
            current_commit_files.append(line.replace("\\", "/"))

    if current_commit_files:
        process_commit(current_commit_files)

    return change_frequency, co_change_sets, pair_co_changes
