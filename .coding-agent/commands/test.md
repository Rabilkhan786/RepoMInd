Design or implement focused tests using the RED -> GREEN -> REFACTOR workflow.

1. Inspect the target code and existing tests using virtual `/` paths.
2. List behaviors to cover: happy path, edge cases, boundary inputs, and error states.
3. Keep tests small, isolated (use tmp_path / mocks where appropriate), and deterministic.
4. Never claim a test passed without actually executing it in Build mode with approval.
5. In Ask/Plan mode, present the proposed test cases without modifying files.