---
name: testing
description: Test-Driven Development workflow principles (RED-GREEN-REFACTOR) for focused, reliable tests.
---
# Testing Workflow

Adapted from `tdd-workflow`.

1. Inspect the target behavior and existing test conventions using virtual `/` paths.
2. Cover normal behavior, edge cases, boundary inputs, and error states.
3. Keep tests isolated, deterministic, and small (use temp dirs and fakes instead of real external mutations).
4. **RED -> GREEN -> REFACTOR:** Write the failing test first, make the minimal fix, then clean up safely.
5. Never claim a test passed without observed exit code 0.