---
name: refactoring
description: Review code or diffs for clarity and apply safe, behavior-preserving simplifications.
---
# Refactoring Workflow

Adapted from `simplify-code`.

1. Limit scope strictly to requested files or the active diff using virtual `/` paths.
2. Look for high-confidence simplifications: redundant wrappers, needless complexity, or meaningful duplication.
3. Keep error handling, validation, security checks, and public contracts unchanged.
4. Do not touch unrelated files or invent speculative abstractions.
5. In Build mode (with approval), apply minimal edits and run relevant checks afterward.