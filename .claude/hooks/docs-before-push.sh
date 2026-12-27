#!/bin/bash
# PreToolUse hook (Bash): stop a `git push` from this repo when the commits
# about to go out change code and
#   - none of them has a 「验证：」 line in its body, or
#   - one of them edits Doc/log.md (only the CTO's daily review writes it).
# See "Before Every Push" in CLAUDE.md.
#
# Bypass for a change that truly needs no record: put [no-docs] in a commit
# message in the range being pushed.
#
# Registered twice: in this repo's .claude/settings.json (sessions started in
# the repo) and in ~/.claude/settings.json with HOOK_SCOPE=user (sessions
# started elsewhere, e.g. OpenClaw from $HOME). The user copy steps aside when
# the project copy is already loaded, so the check never runs twice.

REPO="$(cd "$(dirname "$0")/../.." && pwd)"

if [ "$HOOK_SCOPE" = "user" ] && [ "$CLAUDE_PROJECT_DIR" = "$REPO" ]; then
  exit 0
fi

INPUT="$(cat)"
read -r CMD_IS_PUSH CMD_TOUCHES_REPO <<<"$(REPO="$REPO" python3 -c '
import json, os, re, sys
d = json.loads(sys.stdin.read() or "{}")
cmd = (d.get("tool_input") or {}).get("command", "")
cwd = d.get("cwd", "")
repo = os.environ["REPO"]
push = bool(re.search(r"\bgit\b[^|;&\n]*\bpush\b", cmd))
here = cwd == repo or cwd.startswith(repo + "/") or repo in cmd or os.path.basename(repo) in cmd
print(int(push), int(here))
' <<<"$INPUT")"

[ "$CMD_IS_PUSH" = "1" ] && [ "$CMD_TOUCHES_REPO" = "1" ] || exit 0

# Only the commits this push adds: not merges, and nothing origin already has.
new_commits() { git -C "$REPO" log --no-merges "$@" HEAD --not --remotes=origin 2>/dev/null; }

FILES="$(new_commits --name-only --format= | sort -u)"
CODE="$(echo "$FILES" | grep -v -E '^$|\.md$|^Doc/|^\.impeccable/|^\.claude/')"
[ -n "$CODE" ] || exit 0

BODY="$(new_commits --format=%B)"
echo "$BODY" | grep -q '\[no-docs\]' && exit 0

WHY=""
echo "$BODY" | grep -q -E '^验证(：|:)' ||
  WHY="  - no commit has a 「验证：」 line: write 原因、改法、验证 in the commit body"
echo "$FILES" | grep -q -x 'Doc/log.md' &&
  WHY="$WHY${WHY:+
}  - a commit edits Doc/log.md: only the CTO writes it, take that change out"

if [ -n "$WHY" ]; then
  {
    echo "Push blocked (CLAUDE.md → \"Before Every Push\"):"
    echo "$WHY"
    echo "Fix the commits, then push again. Also check the docs this change touches:"
    echo "CLAUDE.md, PRODUCT.md, Doc/ai_service.md, the area's Doc/*.md."
    echo "If the change truly needs no record, add [no-docs] to a commit message."
    echo "Code files in this push:"
    echo "$CODE" | sed 's/^/  /'
  } >&2
  exit 2
fi
exit 0
