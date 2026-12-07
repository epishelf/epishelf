# Contributor instructions

- Read `docs/design.md` before changing contracts or adding datasets.
- Readers read formats, never packaging: see `docs/design.md#formats-packaging-and-readers` before adding one.
- Preserve source meaning; never infer action semantics or alignment from shapes,
  silently drop fields, or substitute failed samples.
- Update source-backed tests and the release's checks (`catalog/evidence.py`, rendered into
  `docs/catalog.md#releases`) when changing dataset mappings. Distinguish reference, reader coverage and sampled
  validation.
- Use `uv`. Keep `uv.lock` untracked and advance `tool.uv.exclude-newer` deliberately.
- Run Ruff lint/format checks and pytest before handing off code changes.
- Write code, documentation, and commit messages in English.
- Do not commit private paths, hostnames, credentials or site-specific instructions.
