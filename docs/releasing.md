# Releasing EviCortex and archiving it on Zenodo

Every tagged release produces a GitHub Release with verified files, and Zenodo turns each
GitHub Release into a citable, DOI-bearing archive. This page covers the one-time Zenodo
setup and the steps for each release.

## What a release contains

Pushing a tag `v<version>` runs [`.github/workflows/release.yml`](../.github/workflows/release.yml).
It refuses to publish unless `pyproject.toml`, `evicortex.__version__` and
[`CITATION.cff`](../CITATION.cff) all carry the tagged version. It then builds and installs the
package, runs the CLI demo against the installed wheel, and publishes a GitHub Release with:

| File | Purpose |
| --- | --- |
| `evicortex_research-<version>-py3-none-any.whl` | Installable wheel |
| `evicortex_research-<version>.tar.gz` | Source distribution |
| `CITATION.cff` | Citation metadata for this exact version |
| `SHA256SUMS` | Checksums for the three files above |
| Source code (zip / tar.gz) | Added by GitHub automatically; this is what Zenodo archives |

Versions with `a`, `b`, `rc` or `.dev` (for example `0.3.0a1`) are marked as pre-releases.

## One-time Zenodo setup (repository owner)

1. Sign in to [Zenodo](https://zenodo.org/) with the GitHub account that owns the repository,
   and link your ORCID under your Zenodo profile if you have one.
2. Open **GitHub** in the Zenodo account menu (<https://zenodo.org/account/settings/github/>),
   click **Sync now**, and switch on `Varun-SV/EviCortex`.
3. Publish the next release as below. Zenodo receives the GitHub Release, archives the source
   archive, and mints two DOIs: one for that version and one *concept DOI* that always resolves
   to the latest version.
4. Put the concept DOI in `CITATION.cff` (`doi:` field) and in the README badge, so people cite
   the project rather than one version unless they need to pin it.

The setup is done. The concept DOI is
[10.5281/zenodo.24963227](https://doi.org/10.5281/zenodo.24963227). Version DOIs: 0.3.0 is
[10.5281/zenodo.24963228](https://doi.org/10.5281/zenodo.24963228). Add each new version DOI
to `identifiers` in `CITATION.cff` and to the README after Zenodo archives the release.

## If the release was created by hand

Publishing a release from GitHub's web page also creates the tag. The workflow then sees that
the release already exists, keeps its notes, and attaches the verified files to it. To attach
files to an existing release again, run the **Release** workflow manually from the Actions tab
with that tag (for example `v0.3.0`), or run
`gh workflow run release.yml -f tag=v0.3.0`.

Zenodo reads its record metadata (title, authors, abstract, keywords, licence, version) from
`CITATION.cff`. There is deliberately no `.zenodo.json`: Zenodo ignores `CITATION.cff` completely
when `.zenodo.json` exists, and keeping one source avoids the two drifting apart.

## Cutting a release

```bash
git switch main && git pull
python tools/release.py prepare 0.3.0          # sets the version everywhere and today's date
python tools/release.py check                  # CI runs the same check on every pull request
# optional: write curated notes in docs/release-notes/v0.3.0.md
git commit -am "Release 0.3.0"                 # merge this through a pull request as usual
# after the release commit is on main:
git tag -a v0.3.0 -m "EviCortex 0.3.0" && git push origin v0.3.0
```

If `docs/release-notes/v<version>.md` exists on the tagged commit, its text opens the release
notes and GitHub's generated list of merged pull requests follows it.

The workflow publishes the GitHub Release a few minutes after the tag is pushed, and the
Zenodo record usually appears shortly after that. If `CITATION.cff` changes in a way Zenodo
cannot read, the release still publishes on GitHub but the Zenodo record shows an error on the
Zenodo GitHub page; fix the metadata and cut a new patch release.

Before tagging, update the `authors` list in `CITATION.cff` if new people should be credited.
