# Plan — release v0.7.2

Git-flow, branched from `develop` at `e4d2850`. No GPU required: the release touches version state
and documentation only.

## 1. Version statements

1. `CMakeLists.txt` — `project(rfdetr_inference VERSION 0.7.2 ...)`.
2. `vcpkg.json` — `"version-string": "0.7.2"`.
3. `README.md` — badge and release-tag link to `v0.7.2`.
4. `specs/tech-stack.md` — the `project()` version sentence.
5. `AGENTS.md` — project release baseline.

## 2. Changelog

6. `CHANGELOG.md` — rename `[Unreleased]` to `[v0.7.2] - 2026-12-12`; open an empty
   `[Unreleased]` above it; update the comparison links.

## 3. Spec sync

7. `specs/roadmap.md` — baseline to v0.7.2 with the release date, replace the `Unreleased` bullet
   with the released summary.
8. This directory — release spec triple.

## 4. Pre-commit gate

9. `./scripts/check_version_sync.sh` and `./scripts/check_dockerfile_parity.sh`.
10. Default build and `ctest --test-dir build --output-on-failure`.
11. clang-format 18.1.8, clang-tidy 18.1.8 and cppcheck per `AGENTS.md` (the tree has no C++ change
    since the gate on `e4d2850`; the run is a confirmation).

## 5. Cut

12. Commit as `release: v0.7.2` on `release/v0.7.2`.
13. `git checkout master && git merge --no-ff release/v0.7.2`.
14. `git tag -a v0.7.2 -m "v0.7.2"`.
15. `git checkout develop && git merge --no-ff master`.
16. `git branch -d release/v0.7.2`.
17. Push `master`, `develop` and the tag after maintainer approval; confirm CI on the tag.

## 6. Publication

18. After the tag's CI is green, record the publication and fresh-clone check in `validation.md`.
