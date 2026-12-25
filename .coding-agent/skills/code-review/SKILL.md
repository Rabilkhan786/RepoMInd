---
name: code-review
description: Systematic checklist for thorough code reviews covering functionality, security, and maintainability.
---
# Code Review Workflow

Adapted from `code-review-checklist`. Follow existing mode and permission rules at all times.

1. **Understand context:** Read target files using virtual `/` paths and note what problem they solve.
2. **Check functionality:** Verify logic correctness, edge cases, and error handling.
3. **Check security:** Look for path escapes, secret leakage, injection, and permission-boundary gaps.
4. **Check quality:** Flag unnecessary complexity, duplication, and unclear naming.
5. **Report honestly:** Cite exact paths and line numbers grouped by severity (critical, major, minor). Never fabricate findings or execute scripts automatically.