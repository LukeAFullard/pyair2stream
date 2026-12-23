# Making a release

For maintainers. A version can be uploaded to PyPI only once: it can be withdrawn, but not
replaced.

## Once, before the first release

1. **PyPI.** Sign in at <https://pypi.org> and open *Your account → Publishing*. Add a
   pending publisher for GitHub with these values:

   | Field | Value |
   |---|---|
   | PyPI project name | `pyair2stream` |
   | Owner | `LukeAFullard` |
   | Repository name | `pyair2stream` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

   This does not reserve the name: the first upload does.
2. **Zenodo.** Sign in at <https://zenodo.org> with GitHub and switch this repository on
   under *GitHub*. Zenodo archives only releases made after this, and gives each a DOI.

## Every release

1. Set the version in `pyproject.toml`, `pyair2stream/__init__.py` and `CITATION.cff`
   (with `date-released`), and give the changes a heading with the version and date in
   `CHANGELOG.md`. The tests check that the four versions agree.
2. If `pyair2stream/` changed since the commit named in
   [validation/REPORT.md](validation/REPORT.md), rerun the
   [validation suite](validation/README.md#running-the-suite).
3. Merge into `main` and wait until every check there is green.
4. On GitHub, open *Releases → Draft a new release*. Create the tag `v` + version (for
   example `v0.6.0`) on `main`, paste the version's section of the changelog, and publish.
   This starts `.github/workflows/publish.yml`, which stops if the tag and the version
   differ, tests the built package and uploads it.
5. Check that `pip install pyair2stream` works in a new environment.
6. Add Zenodo's DOI to `CITATION.cff` and the paper (`paper/preamble.tex`).
