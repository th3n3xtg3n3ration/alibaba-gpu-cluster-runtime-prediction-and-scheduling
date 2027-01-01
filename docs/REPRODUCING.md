# Reproducing the thesis

Run all commands from the repository root, in the environment described in the [README](../README.md#quick-start). Use `requirements-lock.txt`. The saved deep learning models were trained with the PyTorch version listed there, and another version can change the order of the predictions slightly.

## Where each result comes from

| Thesis | Produced by |
|:--|:--|
| Chapter 3, workload figures | Notebooks 01, 02 and 03 |
| Table 6.1, Appendix A, prediction metrics | Notebook 04, metrics in `results/checkpoints/` |
| Table 6.2, scheduling results | Notebook 05, 32 and 256 GPUs |
| Table 6.3, Wilcoxon tests paired by job | `scripts/wilcoxon-jobid.py` |
| Tables 6.5 and 6.6, GPU capacity enforced | `scripts/gpu-tam-tarama.py` |

## Steps

**1. Tests**

```bash
python -m unittest discover tests
```

**2. Figures and tables from the saved notebook outputs**

```bash
python scripts/export_thesis_results.py            # English notebooks
python scripts/export_thesis_results.py --lang tr  # Turkish notebooks
```

The files are written to `results/figures/thesis_export/`.

**3. Run the notebooks again with the saved models**

```bash
python scripts/export_thesis_results.py --force-execute
```

Notebook 04 loads the metrics in `results/checkpoints/` and the models in `results/models/` when they exist, so it does not train again.

**4. Train from scratch**

Move the contents of `results/checkpoints/` and `results/models/` to another folder first, then repeat step 3. This runs the full hyperparameter search and takes much longer.

**5. GPU placement and Wilcoxon tests**

Both scripts need the job table with all predictions. [scripts/README-gpu-sensitivity.md](../scripts/README-gpu-sensitivity.md) explains how to create it.

## Thesis PDF

```bash
cd thesis/latex
tectonic main.tex
```

The folder also compiles on Overleaf with `main.tex` as the main file.
