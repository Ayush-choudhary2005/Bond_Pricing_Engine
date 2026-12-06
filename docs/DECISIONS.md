# Design Decisions

| Topic | Decision | Rationale | Alternatives Considered |
|---|---|---|---|
| CLI framework | `argparse` (stdlib) | Zero extra runtime dependencies; keeps Docker image and lockfile minimal. | `typer`, `click` |
| Python version | `>=3.12` in Docker (`3.12.x-slim`), compatible with `3.12+` | Matches target spec (`Python 3.12`) while allowing local Python `3.14` dev/test if 3.12 is not installed natively. | Strict `<3.13` locally |
