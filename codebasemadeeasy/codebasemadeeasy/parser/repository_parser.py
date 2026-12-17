from pathlib import Path

from parser.python_parser import parse_file


# ==============================================================
# CONVERT FILE PATH TO PYTHON MODULE NAME
# ==============================================================

def module_name_from_path(relative_path):

    path_without_suffix = relative_path.with_suffix("")

    parts = path_without_suffix.parts

    return ".".join(parts)


# ==============================================================
# ANALYZE REPOSITORY
# ==============================================================

def analyze_repository(repository_path):

    repository = Path(
        repository_path
    )

    results = {}

    # ==========================================================
    # FIRST PASS
    # Parse every Python file
    # ==========================================================

    for file_path in repository.rglob(
        "*.py"
    ):

        analysis = parse_file(
            file_path
        )

        relative_path = file_path.relative_to(
            repository
        )

        relative_path = relative_path.as_posix()

        results[
            relative_path
        ] = analysis

    # ==========================================================
    # SECOND PASS
    # Build module -> file mapping
    # ==========================================================

    module_map = {}

    for file in results:

        path = Path(file)

        module_name = module_name_from_path(
            path
        )

        module_map[
            module_name
        ] = file

    # ==========================================================
    # ADD MODULE NAME
    # ==========================================================

    for file, analysis in results.items():

        analysis["module_name"] = (
            module_name_from_path(
                Path(file)
            )
        )

    return results, module_map