---
name: handoff
description: Overwrites root STATUS.md with a lean (<35 lines) session handoff summary before starting a new chat. Use when the user asks to save state, wrap up, or invokes /handoff.
---

# Session Handoff Protocol

Overwrite `STATUS.md` at the repository root with the exact template below.

## Rules
- **Hard cap:** Maximum 35 lines total. Be terse; no prose paragraphs.
- **No directory scans:** Derive state from the current conversation and at most `git status -s` + `git branch --show-current` + `git log -n 1 --oneline`.
- **Overwrite completely:** Never append history; `git log` already stores history.

## Required Format (`STATUS.md`)
```markdown
# Project Status
- **Branch:** `<branch>` | **Last Commit:** `<hash> <msg>`
- **Working Tree:** `clean` or `<short list of modified files>`

## Completed This Session
- <max 4 terse bullets with exact file paths>

## Known Issues / Blockers
- <exact error/bug or "None">

## Next Task
- <1-2 concrete actions + exact target files to read>