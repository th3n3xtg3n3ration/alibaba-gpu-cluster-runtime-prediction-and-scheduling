# GPU placement sensitivity analysis

Reproduces Tables 6.5 and 6.6 of Section 6.3.4, "Scheduling with and without GPU
Constraints".

## What the thesis compares

The scheduling experiments use two placement settings. Both enforce CPU capacity. The
second also enforces the GPU request of each job.

The second setting is not the default of the simulator. The job table the NB05 notebooks
build carries `gpu_demand` but no `num_gpu` column, and `MultiNodeClusterSimulator` reads
the GPU request as `row.get("num_gpu", 0)`, so the check in `Machine.can_fit` never binds.
The constrained condition adds one line and changes nothing else:

    sim_jobs["num_gpu"] = sim_jobs["gpu_demand"]

`gpu_demand` is the integer column, so fractional requests truncated to zero during
preprocessing stay zero here as well. Section 7.4 states that limitation.

## Files

| File | What it is |
|---|---|
| `gpu-tam-tarama.py` | The full sweep. 21 policies, two clusters, both settings, 84 runs. Records mean JCT, mean waiting time and P95 waiting time. |
| `gpu-ablasyon-sonuc.json` | Its output, the source of Tables 6.5 and 6.6. |
| `gpu-kisiti-tahminli.py` | A faster variant that loads only the three categorical tree models and needs no PyTorch. Useful as a smoke test. |
| `wilcoxon-jobid.py` | Recomputes the Wilcoxon columns of Table 6.3 pairing on `job_id`, and prints the positional result beside it. |
| `wilcoxon-jobid.json` | Its output. |

## How to run

The sweep needs the `sim_jobs` table with every `pred_*` column. Build it once by executing
cells 0 to 20 of `notebooks/en/05_scheduler_evaluation_32_gpu.ipynb` with the repository
virtual environment and saving the frame to Parquet. That takes about ten minutes and avoids
retraining any model.

    venv/bin/python scripts/gpu-tam-tarama.py /path/to/sim_jobs.parquet scripts/gpu-ablasyon-sonuc.json
    venv/bin/python scripts/wilcoxon-jobid.py  /path/to/sim_jobs.parquet scripts/wilcoxon-jobid.json

Use the repository virtual environment, not a system Python. The deep learning checkpoints
were produced with the PyTorch version pinned there.

## Checks the output should pass

Mean JCT minus mean waiting time is the mean runtime of the test set and must be the same in
all 84 runs, 6,029.747 s. Every run should report 16,437 jobs, because no job is excluded
under either setting.
