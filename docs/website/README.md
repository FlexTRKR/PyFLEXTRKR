# Documentation website

The website [flextrkr.github.io/PyFLEXTRKR](https://flextrkr.github.io/PyFLEXTRKR/) is built from the Markdown files and the docstrings of this repository. There is no second copy of the text to maintain: a change of a document or a docstring is on the website a few minutes after the merge to `main`.

## Common tasks

| Task | What to do |
|---|---|
| Change a page | Edit the Markdown file |
| Add a page | Add the Markdown file, and a row with a link to it in a table of [docs/README.md](../README.md). The tables make the menu of the website |
| Add a section | Add a heading (`##`) with a table in [docs/README.md](../README.md) |
| Change the function reference | Edit the docstring in the code |
| Add an image | Follow [docs_assets.md](../docs_assets.md); images are not stored in the repository |

## Look at the website before a merge

Install the packages once, in an environment of its own, then build:

```bash
mamba create -n flextrkr-docs python=3.12 pip
mamba activate flextrkr-docs
pip install -r docs/website/requirements.txt
python docs/website/build.py
```

Then open `build/website/html/index.html` in a browser. Files that are not in git yet are left out: run `git add` for a new page first. The build stops with an error if a link between two pages is broken. Other warnings, mostly about the layout of docstrings, are in `build/website/warnings.txt`.

## How it is published

The GitHub Action [docs.yml](../../.github/workflows/docs.yml) builds the website for every pull request, as a check, and publishes it after every merge to `main`.

It needs one setting of the GitHub repository, set once by an administrator: **Settings > Pages > Build and deployment > Source: GitHub Actions**.

## Files

| File | What it does |
|---|---|
| [build.py](build.py) | Collects the Markdown files, points links to code files to GitHub, makes the menu, and runs Sphinx |
| [conf.py](conf.py) | Settings of Sphinx: theme, extensions, reading of the docstrings |
| [requirements.txt](requirements.txt) | Packages for the build |
