---
name: planning
description: Turn a coding request into a single concise, actionable, atomic checklist before editing code.
---
# Concise Planning Workflow

Adapted from `concise-planning`.

1. **Scan context:** Read relevant files, docs, and constraints using virtual `/` paths.
2. **Minimal questions:** Ask at most 1-2 questions only if genuinely blocking correctness or safety.
3. **Structured plan:**
   - **Approach:** 1-3 sentences on what and why.
   - **Scope:** In / Out bullet lists.
   - **Action Items:** 6-10 atomic, ordered, verb-first tasks.
   - **Validation:** Concrete tests/checks proving each requirement.
4. Never modify files during planning.