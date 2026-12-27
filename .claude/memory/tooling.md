---
name: tooling
description: Read this file before you change pre-commit, CI, ty, coverage or the pytest configuration.
metadata:
  type: project
---

- ty is in the `dev` group, so `uv.lock` holds its version. The ty hook is a local hook: `uv run --locked ty check`. The ty-pre-commit hook runs `uv check`, which refuses the conflicting `cpu` and `cuda` extras. CI runs `uv run ty check`.
- Do not set `exclude-newer` in `[tool.uv]`, because it also refuses a young security fix. `uv sync --upgrade` takes the newest version on PyPI. `cooldown` in `.github/dependabot.yml` delays the version updates and lets the security updates through at once.
- CI installs with `uv sync --locked --extra cpu`, so a `uv.lock` that does not agree with `pyproject.toml` stops CI.
- `[tool.ty.environment]` sets `python-platform = "linux"`, because the server runs on Linux. On Windows, ty types `multiprocessing.Pipe` as `PipeConnection` and reports errors that do not exist on Linux.
- `[tool.ty.src]` includes `src` only. The tests use fakes and wrong values on purpose.
- The text lint of the agent reports many hits in the older lines of `README.md`. Fix only the lines that you change.
- The droast hook builds droast with cargo on its first run.
- pre-commit has no pytest hook. CI runs the tests before it builds the images.
- The coverage gate is 85 %. Coverage does not see the code that runs in the spawned worker process.
- Pin each GitHub action by its commit SHA, with the version in a comment. Dependabot updates the SHA.
- Dependabot ignores the major updates of `huggingface-hub`. gradio 6 requires `huggingface-hub<2`, and the update to 2.0.0 made uv downgrade gradio to 5.38.2. Remove the rule when gradio supports `huggingface-hub` 2.
- The one exception is `ALERTua/ci-workflows`, which the owner trusts. Refer to its workflows by the version tag, for example `@v3.0.0`. Dependabot proposes each newer tag.
- `docker-image.yml` builds the images through `docker-build.yml` of `ALERTua/ci-workflows`: on buildkit of alert-server when it answers through the tailnet, otherwise on GitHub. A manual run with `alert-server` off builds on GitHub.
- On alert-server, the CI of a pull request that does not change `pyproject.toml` or `uv.lock` takes about 3 minutes, because BuildKit takes the layer of the packages from its cache. A change of the dependencies rebuilds that layer, and the CI then takes 16 to 23 minutes. Set the CI timer from these numbers.
- `paths-ignore` of the `pull_request` trigger looks at the whole diff of the pull request, so it does not stop a later push of only `.md` files. The job `changes` calls `changes.yml` of `ALERTua/ci-workflows`, and `test` and the image builds run only when its output `code` is `true`. A push of only `.md` files to an open pull request therefore runs no tests and builds no image.
