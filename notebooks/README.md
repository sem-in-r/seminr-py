# Notebooks

Narrative, GitHub-viewable walkthroughs of `seminr`. Unlike the runnable scripts
in [`../demos`](../demos), these render inline — path diagrams and result tables
show up directly on GitHub, so you can read them without installing anything.

| Notebook | What it covers |
| --- | --- |
| [`getting-started.ipynb`](getting-started.ipynb) | The full PLS-SEM workflow on the ECSI `mobi` dataset: specify → estimate → inspect → plot, plus bootstrapping and the HTMT discriminant-validity network. **Start here.** |

## Running them yourself

```bash
pip install "seminr[plot]" jupyter
jupyter lab   # then open a notebook
```

## Regenerating the baked outputs

The committed `.ipynb` is the source of truth. To re-execute and refresh its
outputs (e.g. after an API change):

```bash
uv sync --group notebooks
uv run jupyter nbconvert --to notebook --execute --inplace \
    notebooks/getting-started.ipynb
```
