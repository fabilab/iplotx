# Maintenance
## Testing code
To run tests, use:

1. `uv sync --groups test`

2. `uv run pytest`

## Testing docs
To run docs tests, use:

1. `uv sync --groups docs`

2. `uv run sphinx-build docs/source docs/build`

If you get `sphinx-gallery` errors, try deleting `docs/source/gallery` and `docs/build` and rerun sphinx.

## New release
To make a new release, follow these steps:

1. Ensure tests pass locally via:
    ```bash
    uv run pytest
    ```

2. Ensure tests pass on CI, including `graph-tool`.

3. Bump the version in `iplotx/version.py`. Ensure CI passes again.

4. Create a new release on GitHub, and assign it a new tag with the semantic version number. There is a GitHub Action that will automatically publish the new version to PyPI.

## Adding data providers
In general, new providers are preferrably added to their individual external repositories using the [entry point](https://iplotx.readthedocs.io/en/latest/providers.html#creating-a-custom-data-provider) mechanism. That way, API-breaking changes on the provider
side are more likely to be noticed.

If that is not possible, the provider can be added to `iplotx` directly by creating a new file in `iplotx/ingest/providers/network` (or the respective folder for trees). See the existing providers for examples.
