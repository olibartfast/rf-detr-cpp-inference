# Plan — release v0.7.3

Git-flow, branched from `develop` at `5491249`. No GPU required: the release touches version state
and documentation only.

## 1. Version statements

1. `VERSION` — `0.7.3`.
2. `vcpkg.json` — `"version-string": "0.7.3"`.
3. `README.md` — badge and release-tag link to `v0.7.3`.
4. `specs/tech-stack.md` — the root `VERSION` declaration sentence.
5. `AGENTS.md` — project release baseline.

## 2. Changelog

6. `CHANGELOG.md` — rename `[Unreleased]` to `[v0.7.3] - 2026-12-27`; open an empty
   `[Unreleased]` above it; update the comparison links.

## 3. Spec sync

7. `specs/roadmap.md` — baseline to v0.7.3 with the release date, replace the `Unreleased` bullet
   with the released summary.
8. This directory — release spec triple.

## 4. Pre-commit gate

9. `./scripts/check_version_sync.sh` and `./scripts/check_dockerfile_parity.sh`.
10. Default build and `ctest --test-dir build --output-on-failure` (plus `run_tests`).
11. clang-format 18.1.8, clang-tidy 18.1.8 and cppcheck per `AGENTS.md`.
12. `./scripts/scoreboard.sh`.

## 5. Cut

13. Commit as `release: v0.7.3` on `release/v0.7.3`.
14. `git checkout master && git merge --no-ff release/v0.7.3`.
15. `git tag -a v0.7.3 -m "v0.7.3"`.
16. `git checkout develop && git merge --no-ff master`.
17. `git branch -d release/v0.7.3`.
18. Push `master`, `develop` and the tag after maintainer approval; wait for CI on the tag, master
    and develop.

## 6. Publication

19. Verify a fresh clone of tag `v0.7.3` configures, builds and passes 11/11 CTest.
20. Publish the GitHub release after the tag's CI is green, including the unverified-sanitizer
    note if the Jetson 1000-frame runs are still in progress.
21. Update `validation.md` with the tag commit, CI results, fresh-clone check and publication
    state; commit and push on `develop`, then wait for CI to be green.
