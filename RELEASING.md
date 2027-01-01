# Releasing

`elbi-core`, `elbi-agent`, `elbi-cli` and `elbi` ship together, and
[`release.yml`](.github/workflows/release.yml) handles that part. This page is what happens
before it.

## Why the order matters

`release.yml` fires on `release: published`. By then the tag exists and the distributions are
already building, so anything that edits the repository at that point lands after the release
it was meant to describe. The changelog is built *before* the tag, in an ordinary pull
request.

## Steps

1. Bump the version everywhere it is written down:

   - `version =` in each of the four `packages/*/pyproject.toml`.
   - `__version__` in each package's `src/<package>/__init__.py`. towncrier reads the
     version from `elbi_core`'s.
   - Every sibling floor in those `pyproject.toml` files (`elbi-core>=`, `elbi-cli>=`,
     `elbi-agent>=`), raised to the new version.
   - The server and PyPI package versions in [`server.json`](server.json).

   Then run `uv lock` with a uv no older than the one that last wrote `uv.lock`, an older
   uv rewrites marker lines across the file and buries the four version lines in noise.
   [`tests/test_release_versions.py`](tests/test_release_versions.py) fails if any of
   these was missed.

2. Build the changelog:

   ```bash
   uv run towncrier build --version <X.Y.Z> --yes
   ```

   This writes a new section into `CHANGELOG.md` from everything in
   [`changelog.d/`](changelog.d), then deletes the fragments. Preview it first with
   `--draft`, which writes nothing and deletes nothing.

3. Open a pull request with the version bump and the changelog, and merge it. Label it
   `skip-news`: cutting a release is not a change a user notices separately from its
   contents.

4. Tag the merge commit and publish a GitHub release. That fires `release.yml`, which builds
   every package, resolves the built wheels the way a user will, and publishes each one to
   PyPI over Trusted Publishing.

## After

The four uploads run as parallel jobs, so a release can land part-way: `elbi` on the index
requiring an `elbi-core` that never uploaded. Re-running the workflow fixes it, because every
upload sets `skip-existing`, but nothing detects it for you.

Confirm from a clean environment:

```bash
uv venv /tmp/elbi-release-check
uv pip install --python /tmp/elbi-release-check elbi==<X.Y.Z>
/tmp/elbi-release-check/bin/elbi --version
```

Installing `elbi` resolves the other three from PyPI, so this fails if any of the four is
missing.

### Publish the MCP Registry listing

After the PyPI install succeeds, use the tagged checkout to publish
[`server.json`](server.json) to the [MCP Registry](https://modelcontextprotocol.io/registry/quickstart).
Authenticate to the organization namespace using
[GitHub Actions OIDC or an organization owner's GitHub token](https://modelcontextprotocol.io/registry/authentication#personal-vs-organization-namespaces),
then run `mcp-publisher publish`. The Registry checks the `mcp-name` marker in the
packaged PyPI README. Confirm the matching version appears in the
[official listing](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.intelligible%2Felbi/versions/latest).
