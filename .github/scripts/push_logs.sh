#!/usr/bin/env bash
# Publish the training log and outputs in llm_out/ to the branch given as $1 (force-pushed snapshot),
# so progress can be followed without access to the Actions UI.
set -e
BRANCH="$1"
TMP=$(mktemp -d)
cp -r "$GITHUB_WORKSPACE"/llm_out/. "$TMP"/ 2>/dev/null || true
cd "$TMP"
git init -q
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -A
git commit -qm "Training snapshot $(date -u +%H:%M)" || exit 0
git push -qf "https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" HEAD:refs/heads/"$BRANCH"
