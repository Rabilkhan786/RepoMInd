---
name: debugging
description: Use when encountering any bug, test failure, or unexpected behavior, before proposing fixes.
---
# Systematic Debugging Workflow

Adapted from `systematic-debugging`. Core rule: **no fixes without root-cause investigation first.**

1. Capture the exact error, traceback, or failing behavior.
2. Read the responsible files using virtual `/` paths.
3. Form a single evidence-backed hypothesis separating facts from guesses.
4. Propose the smallest root-cause fix at the source.
5. Only in Build mode (with approval), apply the fix and run the smallest verification check. Report real exit codes.