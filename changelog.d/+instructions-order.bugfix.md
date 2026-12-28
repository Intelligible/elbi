The MCP server's instructions now start with looking for a saved analysis and saving new
ones, followed by the project's `ai_context`. Claude Code passes on only about the first
4,000 characters, so `ai_context` came after the cut and never reached the model.
