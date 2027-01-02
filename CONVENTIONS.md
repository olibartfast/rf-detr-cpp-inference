# Conventions

## Branching

`master` is the only long-lived branch. Start short-lived feature and fix branches from an up-to-date `master`, merge them back after validation, and delete them. Release tags are created from verified `master` commits. Do not create a `develop` branch or a separate release branch.

Canonical project instructions live in AGENTS.md (same directory).
Run Aider with: `aider --read AGENTS.md` to load build/test/lint conventions
for rf-detr-cpp-inference.
