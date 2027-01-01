# Scripts

| File | Purpose |
|:--|:--|
| `run_all_experiments.sh` | Runs the tests and exports the figures and tables |
| `export_thesis_results.py` | Extracts figures (PNG) and tables (HTML) from the notebook outputs |
| `gpu-tam-tarama.py` | All 21 policies with and without the GPU constraint (Tables 6.5 and 6.6) |
| `gpu-kisiti-tahminli.py` | Faster check with the three categorical tree models only |
| `wilcoxon-jobid.py` | Wilcoxon tests paired by job (Table 6.3) |
| `*.json` | Saved output of the two full scripts |

```bash
bash scripts/run_all_experiments.sh          # tests and export
bash scripts/run_all_experiments.sh test     # tests only
bash scripts/run_all_experiments.sh export   # export only
bash scripts/run_all_experiments.sh run      # execute notebooks without outputs, then export
bash scripts/run_all_experiments.sh force    # execute all notebooks again, then export
bash scripts/run_all_experiments.sh tr       # export from the Turkish notebooks
```

The export writes 28 figures and 17 tables to `results/figures/thesis_export/`. See [README-gpu-sensitivity.md](README-gpu-sensitivity.md) for the GPU placement and Wilcoxon scripts, and [docs/REPRODUCING.md](../docs/REPRODUCING.md) for the full workflow.
