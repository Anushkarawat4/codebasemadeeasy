from analysis.git_analyzer import (
    is_git_repository,
    get_current_commit,
    get_current_branch,
    get_commit_info,
    get_changed_files,
    get_numstat,
    get_commits,
    analyze_commit
)


repository_path = r"test_repos\CodeAnalyzerTest"


print("\nGIT REPOSITORY")
print("==============================")

print(
    is_git_repository(
        repository_path
    )
)


print("\nCURRENT COMMIT")
print("==============================")

print(
    get_current_commit(
        repository_path
    )
)


print("\nCURRENT BRANCH")
print("==============================")

print(
    get_current_branch(
        repository_path
    )
)


print("\nCOMMIT INFO")
print("==============================")

info = get_commit_info(
    repository_path
)

for key, value in info.items():

    print(
        f"{key}: {value}"
    )


print("\nCHANGED FILES")
print("==============================")

changes = get_changed_files(
    repository_path
)

for change in changes:

    print(
        change
    )


print("\nNUMSTAT")
print("==============================")

stats = get_numstat(
    repository_path
)

for item in stats:

    print(
        item
    )


print("\nRECENT COMMITS")
print("==============================")

commits = get_commits(
    repository_path,
    limit=10
)

for commit in commits:

    print(
        commit
    )


print("\nFULL COMMIT ANALYSIS")
print("==============================")

analysis = analyze_commit(
    repository_path
)

print(
    analysis
)