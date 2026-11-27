#!/bin/sh
# Builds the single-commit public snapshot of the release (tag v1.0) in a NEW directory. No remote is added and nothing is pushed.
#   usage: sh scripts/make_snapshot.sh [DEST]          (default: ../submission-repo; refuses a destination that already holds a git repository; an existing one-commit snapshot is rebuilt in place (tracked files dropped with git rm, re-exported, the single commit amended, tag v1.0 moved); an unfinished export without .git is overwritten file by file)
# Steps: export the tracked tree of tag v1.0 -> drop internal process files (briefs, open-question notes, Phase 1 tracer outputs) -> write the snapshot README
# -> scan (scripts/snapshot/scan_snapshot.py: no raw assessment file by sha256, no raw-data columns or row ids outside the prediction files, no absolute /Users or /home paths, no secrets, no file over 5 MB) -> `git init`, ONE commit with the existing git identity
# (read from this repository's git config unless SNAPSHOT_NAME and SNAPSHOT_EMAIL are both set; no trailer lines), tag v1.0.
set -e
cd "$(dirname "$0")/.."
SRC=$(pwd); DEST=${1:-"$SRC/../submission-repo"}
git rev-parse -q --verify refs/tags/v1.0 >/dev/null || { echo "tag v1.0 does not exist: create it on the release branch first"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "working tree not clean"; exit 1; }
[ "$(git rev-parse v1.0^{commit})" = "$(git rev-parse HEAD)" ] || { echo "HEAD is not tag v1.0"; exit 1; }
REBUILD=0
if [ -e "$DEST/.git" ]; then
  [ "$(git -C "$DEST" rev-list --count HEAD)" = "1" ] || { echo "$DEST holds a repository with more than one commit: choose another destination"; exit 1; }
  REBUILD=1; git -C "$DEST" rm -rq . ; git -C "$DEST" status --porcelain >/dev/null     # rebuild mode: drop the tracked files through git, re-export, amend the single commit
fi
mkdir -p "$DEST"
git archive v1.0 | tar -x -C "$DEST"
PYV=$(.venv/bin/python -c 'import platform; print(platform.python_version())'); OSV="$(sw_vers -productName 2>/dev/null || uname -s) $(sw_vers -productVersion 2>/dev/null || uname -r)"; ARCH=$(uname -m)
# ---- exclusions: internal process / prompt files, open-question notes for the owner, Phase 1 tracer outputs
rm -f "$DEST"/docs/AUDIT3_BRIEF.md "$DEST"/docs/AUDIT3_BRIEF_v2_superseded.md "$DEST"/docs/p3b_open_questions.md "$DEST"/docs/p3c_open_questions.md "$DEST"/docs/p3e_open_questions.md "$DEST"/docs/p3f_open_questions.md "$DEST"/docs/p3h_open_questions.md "$DEST"/docs/p3i_open_questions.md "$DEST"/docs/p3k_open_questions.md "$DEST"/docs/p3l_open_questions.md "$DEST"/docs/p3n_open_questions.md "$DEST"/docs/p3p_open_questions.md
rm -f "$DEST"/outputs/validation_predictions.csv "$DEST"/outputs/december_chart_inputs.csv; rm -rf "$DEST"/outputs/scorer_results
# ---- report and snapshot README
mkdir -p "$DEST/report"; [ -f "${REPORT_PDF:-../submission/report.pdf}" ] && cp "${REPORT_PDF:-../submission/report.pdf}" "$DEST/report/report.pdf"
.venv/bin/python scripts/snapshot/fill_readme.py scripts/snapshot/README_template.md "$DEST/README.md" "$PYV" "$OSV" "$ARCH"
rm -rf "$DEST"/scripts/snapshot/README_template.md
# ---- scans
FAIL=0
.venv/bin/python scripts/snapshot/scan_snapshot.py "$DEST" "$SRC/docs/data_checksums.sha256" || FAIL=1
[ "$FAIL" = 0 ] || { echo "SCAN FAILED: fix before committing"; exit 1; }
# ---- one commit
# identity of the single commit: this repository's git identity by default; override with SNAPSHOT_NAME and SNAPSHOT_EMAIL (both), e.g. the GitHub no-reply address
NAME=${SNAPSHOT_NAME:-$(git config user.name)}; EMAIL=${SNAPSHOT_EMAIL:-$(git config user.email)}
[ -z "$SNAPSHOT_NAME$SNAPSHOT_EMAIL" ] || { [ -n "$SNAPSHOT_NAME" ] && [ -n "$SNAPSHOT_EMAIL" ]; } || { echo "set both SNAPSHOT_NAME and SNAPSHOT_EMAIL, or neither"; exit 1; }
[ -n "$NAME" ] && [ -n "$EMAIL" ] || { echo "git user.name / user.email not set"; exit 1; }
cd "$DEST"
if [ "$REBUILD" = 1 ]; then
  git config user.name "$NAME"; git config user.email "$EMAIL"
  git add -A; git commit -q --amend --no-edit --reset-author; git tag -f v1.0 >/dev/null
else
  git init -q -b main
  git config user.name "$NAME"; git config user.email "$EMAIL"
  git add -A
  git commit -q -m "Freight rate prediction: candidate-v3, validation approach, report and evidence"
  git tag v1.0
fi
echo "commits: $(git rev-list --count HEAD)   tag: $(git tag)   size: $(du -sh . | cut -f1) (working tree incl. .git)   files: $(git ls-files | wc -l)"
git remote -v | grep -q . && echo "REMOTE PRESENT" || echo "no remote (nothing pushed)"
