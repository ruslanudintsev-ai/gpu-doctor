# AGENTS.md

Rules for AI agents and contributors working in this repository.

- Public open-source project: keep docs, issues and commit messages in English.
- Branch names follow `<type>/<slug>` (`feat`, `fix`, `docs`, `chore`, `refactor`, `test`, `perf`, `infra`).
- Commits follow Conventional Commits: `<type>(<scope>): <summary>` (up to 72 chars).
- Never commit secrets, tokens, `.env` files, raw user data or build artifacts.
- Keep dependencies minimal and the install path simple.
- Add or update tests for behaviour changes; CI must stay green.
- Changes reach `main` only through a pull request.
