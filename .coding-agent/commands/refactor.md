Simplify and clean up the requested code while preserving exact behavior.

1. Inspect only the target files/diff using virtual `/` paths.
2. Identify high-confidence issues: dead code created by changes, unnecessary complexity, deep nesting, or meaningful duplication.
3. Preserve public APIs, routes, error handling, validation, and security checks.
4. Do not reformat or touch unrelated files.
5. In Build mode (only after approval), apply minimal edits and run the smallest relevant verification.