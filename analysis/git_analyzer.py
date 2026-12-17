import subprocess
from pathlib import Path


# ==========================================================
# RUN GIT COMMAND
# ==========================================================

def run_git(
    repository_path,
    *arguments
):

    repository_path = Path(
        repository_path
    )

    result = subprocess.run(

        [
            "git",
            *arguments
        ],

        cwd=repository_path,

        capture_output=True,

        text=True,

        encoding="utf-8",

        errors="replace"
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"Git command failed:\n"
            f"git {' '.join(arguments)}\n\n"
            f"{result.stderr}"
        )

    return result.stdout.strip()


# ==========================================================
# CHECK WHETHER DIRECTORY IS A GIT REPOSITORY
# ==========================================================

def is_git_repository(
    repository_path
):

    try:

        run_git(
            repository_path,
            "rev-parse",
            "--is-inside-work-tree"
        )

        return True

    except RuntimeError:

        return False


# ==========================================================
# CURRENT COMMIT
# ==========================================================

def get_current_commit(
    repository_path
):

    return run_git(

        repository_path,

        "rev-parse",

        "HEAD"
    )


# ==========================================================
# CURRENT BRANCH
# ==========================================================

def get_current_branch(
    repository_path
):

    return run_git(

        repository_path,

        "branch",

        "--show-current"
    )


# ==========================================================
# COMMIT INFORMATION
# ==========================================================

def get_commit_info(
    repository_path,
    commit="HEAD"
):

    commit_hash = run_git(

        repository_path,

        "rev-parse",

        commit
    )

    author = run_git(

        repository_path,

        "show",

        "-s",

        "--format=%an",

        commit
    )

    email = run_git(

        repository_path,

        "show",

        "-s",

        "--format=%ae",

        commit
    )

    message = run_git(

        repository_path,

        "show",

        "-s",

        "--format=%s",

        commit
    )

    date = run_git(

        repository_path,

        "show",

        "-s",

        "--format=%aI",

        commit
    )

    return {

        "commit": commit_hash,

        "author": author,

        "email": email,

        "message": message,

        "date": date
    }


# ==========================================================
# GET PREVIOUS COMMIT
# ==========================================================

def get_parent_commit(
    repository_path,
    commit="HEAD"
):

    try:

        return run_git(

            repository_path,

            "rev-parse",

            f"{commit}^"
        )

    except RuntimeError:

        return None


# ==========================================================
# GET CHANGED FILES
# ==========================================================

def get_changed_files(
    repository_path,
    commit="HEAD"
):

    parent = get_parent_commit(

        repository_path,

        commit
    )

    # ------------------------------------------------------
    # First commit has no parent.
    # ------------------------------------------------------

    if parent is None:

        output = run_git(

            repository_path,

            "show",

            "--format=",

            "--name-status",

            commit
        )

    else:

        output = run_git(

            repository_path,

            "diff",

            "--name-status",

            parent,

            commit
        )

    changes = []

    for line in output.splitlines():

        line = line.strip()

        if not line:

            continue

        parts = line.split(
            "\t"
        )

        status = parts[0]

        # --------------------------------------------------
        # Normal modification/add/delete
        # --------------------------------------------------

        if len(parts) >= 2:

            path = parts[1]

        else:

            continue

        change = {

            "status": status,

            "path": path
        }

        # --------------------------------------------------
        # Rename
        #
        # R100 old.py new.py
        # --------------------------------------------------

        if status.startswith("R"):

            if len(parts) >= 3:

                change["old_path"] = parts[1]

                change["path"] = parts[2]

        changes.append(
            change
        )

    return changes


# ==========================================================
# GET NUMSTAT
# ==========================================================

def get_numstat(
    repository_path,
    commit="HEAD"
):

    parent = get_parent_commit(

        repository_path,

        commit
    )

    if parent is None:

        output = run_git(

            repository_path,

            "show",

            "--format=",

            "--numstat",

            commit
        )

    else:

        output = run_git(

            repository_path,

            "diff",

            "--numstat",

            parent,

            commit
        )

    results = []

    for line in output.splitlines():

        line = line.strip()

        if not line:

            continue

        parts = line.split(
            "\t"
        )

        if len(parts) < 3:
            continue

        added = parts[0]

        deleted = parts[1]

        path = parts[2]

        # Binary files may show '-'
        # instead of numbers.

        if added == "-":

            added = 0

        else:

            added = int(added)

        if deleted == "-":

            deleted = 0

        else:

            deleted = int(deleted)

        results.append({

            "path": path,

            "lines_added": added,

            "lines_deleted": deleted,

            "total_changed":
                added + deleted
        })

    return results


# ==========================================================
# GET DIFF
# ==========================================================

def get_diff(
    repository_path,
    commit="HEAD"
):

    parent = get_parent_commit(

        repository_path,

        commit
    )

    if parent is None:

        return run_git(

            repository_path,

            "show",

            "--format=",

            "--unified=3",

            commit
        )

    return run_git(

        repository_path,

        "diff",

        "--unified=3",

        parent,

        commit
    )


# ==========================================================
# GET COMMITS
# ==========================================================

def get_commits(
    repository_path,
    limit=20
):

    output = run_git(

        repository_path,

        "log",

        f"-{limit}",

        "--format=%H%x09%aI%x09%an%x09%s"
    )

    commits = []

    for line in output.splitlines():

        parts = line.split(
            "\t",
            3
        )

        if len(parts) < 4:

            continue

        commits.append({

            "commit": parts[0],

            "date": parts[1],

            "author": parts[2],

            "message": parts[3]
        })

    return commits


# ==========================================================
# FULL COMMIT ANALYSIS
# ==========================================================

def analyze_commit(
    repository_path,
    commit="HEAD"
):

    info = get_commit_info(

        repository_path,

        commit
    )

    changed_files = get_changed_files(

        repository_path,

        commit
    )

    numstat = get_numstat(

        repository_path,

        commit
    )

    numstat_map = {}

    for item in numstat:

        numstat_map[
            item["path"]
        ] = item

    for change in changed_files:

        path = change["path"]

        statistics = numstat_map.get(
            path,
            {}
        )

        change[
            "lines_added"
        ] = statistics.get(
            "lines_added",
            0
        )

        change[
            "lines_deleted"
        ] = statistics.get(
            "lines_deleted",
            0
        )

        change[
            "total_changed"
        ] = statistics.get(
            "total_changed",
            0
        )

    return {

        "commit": info,

        "changed_files": changed_files,

        "total_files_changed":
            len(changed_files),

        "total_lines_added":
            sum(
                item[
                    "lines_added"
                ]
                for item in changed_files
            ),

        "total_lines_deleted":
            sum(
                item[
                    "lines_deleted"
                ]
                for item in changed_files
            )
    }