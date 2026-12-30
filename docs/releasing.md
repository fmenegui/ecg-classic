# Publishing ecgdig to PyPI

The [package workflow](https://github.com/fmenegui/ecg-classic/actions/workflows/publish.yml)
builds the source archive and wheel, checks the metadata with Twine and runs the installed
CLI on a synthetic ECG outside the repository. Pushes to `main` can build and test the package.
Publishing requires a manual run from `main` with the matching package version.

## First publication

1. In [GitHub environments](https://github.com/fmenegui/ecg-classic/settings/environments),
   configure `pypi` to allow deployments only from the `main` branch.
2. In the maintainer's [PyPI publishing settings](https://pypi.org/manage/account/publishing/),
   register a pending GitHub publisher using these exact values.

   | Field | Value |
   |---|---|
   | PyPI project name | `ecgdig` |
   | Owner | `fmenegui` |
   | Repository | `ecg-classic` |
   | Workflow filename | `publish.yml` |
   | Environment | `pypi` |

   If the package already exists under your account, add a trusted publisher in that project's
   settings. A pending publisher does not reserve the package name.
   [PyPI setup guide](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).

## Each release

1. Check the version in `ecgdig/__init__.py` and `CITATION.cff`, update the changelog and review
   [the package description](../PYPI.md). Confirm the tests and build succeeded on the commit to release.
2. Choose **Run workflow** on the [package workflow](https://github.com/fmenegui/ecg-classic/actions/workflows/publish.yml).
   Select `main`. Leave the version empty for a dry run. Enter the exact version without a leading
   `v` to publish. The publication job uses a short-lived identity from GitHub Actions.
3. Check [the package index](https://pypi.org/project/ecgdig/), install the published version in
   a fresh environment and repeat the sample commands. After the first successful publication,
   switch the README installation examples to `python -m pip install ecgdig` and
   `python -m pip install "ecgdig[hybrid]"`.

For local checks in a clean checkout, run the following commands.

```bash
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```
