<div align="center">

<img src="results/figures/project_logo.png" width="160" alt="Project logo">

# Runtime Prediction and Scheduling in Large-Scale GPU Clusters

**Lower prediction error does not mean better scheduling.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn 1.8](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Data: Alibaba PAI](https://img.shields.io/badge/Data-Alibaba_PAI_2020-FF6A00)](data/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Cite this work](https://img.shields.io/badge/Cite-CITATION.cff-blue)](CITATION.cff)

[Main finding](#main-finding) · [Results](#results) · [Quick start](#quick-start) · [Notebooks](#notebooks) · [Reproducing the thesis](docs/REPRODUCING.md) · [Citation](#citation)

</div>

This repository holds the code, trained models, results and LaTeX source of the MSc thesis

> **Multi-Paradigm Runtime Prediction and Heterogeneous Scheduling Optimization in Large-Scale GPU Clusters**
> Hasan Uğur Çelebi, Department of Data Science, Yeditepe University, 2026
> Submitted to the Graduate School in September 2026
> YÖK National Thesis Center, Thesis No. 1043622
> ORCID [0000-0002-7184-1160](https://orcid.org/0000-0002-7184-1160)

## Overview

GPU clusters are shared by many users, and jobs wait in a queue. Running the shortest job first reduces waiting, but the scheduler does not know how long a job will take. A model can predict it.

This thesis trains 18 runtime predictors on the Alibaba PAI trace, uses each one to schedule the same jobs in a simulated cluster, and asks which predictors schedule well.

```mermaid
flowchart LR
    A[Alibaba PAI trace] --> B[18 runtime predictors]
    B --> C[Shortest-job-first<br/>simulation]
    C --> D[Job completion time]
```

## Main finding

**The predictor with the lowest error was not the best one for scheduling. Putting the jobs in the right order mattered more.**

| Example, 32 GPUs | Prediction error (MAE) | Reduction in completion time |
|:--|--:|--:|
| CNN, numeric features | 6,454 s (lower) | 32.49% |
| XGBoost, numeric and categorical features | 6,909 s (higher) | **56.25%** |

The same pattern appears across all 18 predictors. The table shows how strongly each measure is related to the scheduling gain (Pearson correlation, where 0 means no linear relation).

| Measure | 32 GPUs | 256 GPUs |
|:--|--:|--:|
| Order of the jobs (Spearman rank correlation) | **0.74** | **0.65** |
| Prediction error (MAE) | −0.31 | −0.23 |

A lower error still helps a little, but it is a weak guide. This does not mean that a higher error is better.

<p align="center">
  <img src="results/figures/thesis_export/png/nb05-fig06-rank-correlation-256gpu.png" width="720" alt="Scheduling gain of each predictor against its error and its rank correlation, 256-GPU cluster">
</p>

## Results

Models are trained on the first 80% of the trace and tested on the last 20% (16,437 jobs). The table shows the main models with numeric and categorical features. The last two columns give the reduction in mean job completion time compared with first in, first out (FIFO).

| Scheduling by | MAE (s) | 32 GPUs | 256 GPUs |
|:--|--:|--:|--:|
| True runtimes (upper reference) | 0 | 81.59% | 71.21% |
| XGBoost | 6,909 | **56.25%** | 53.92% |
| LSTM | 7,182 | 55.21% | **57.25%** |
| Random Forest | 7,087 | 55.03% | 54.09% |
| LightGBM | **6,352** | 53.68% | 52.92% |
| Smallest resource request, no prediction | – | 22.30% | 29.64% |

No model predicts exact runtimes well, and the best R² is 0.20. All results are in Chapter 6 and Appendix A of the thesis.

## Quick start

```bash
git clone https://github.com/th3n3xtg3n3ration/alibaba-gpu-cluster-runtime-prediction-and-scheduling.git
cd alibaba-gpu-cluster-runtime-prediction-and-scheduling

python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements-lock.txt   # exact versions behind the thesis results

python -m unittest discover tests      # unit tests
bash scripts/run_all_experiments.sh    # tests, then figures and tables from the saved notebook outputs
```

Conda users can run `conda env create -f environment.yaml`. That file sets minimum versions only, so results may differ slightly. Nothing has to be downloaded or trained to inspect the results, because the data sample, the trained models and the executed notebooks are included. [docs/REPRODUCING.md](docs/REPRODUCING.md) explains how to run each step again.

## Notebooks

| Step | English | Turkish |
|:--|:--|:--|
| 0. Data preparation | [notebook](notebooks/en/00_data_preparation.ipynb) | [defter](notebooks/tr/00_veri_hazirlama.ipynb) |
| 1. Data overview | [notebook](notebooks/en/01_data_overview.ipynb) | [defter](notebooks/tr/01_veri_ozeti.ipynb) |
| 2. Workload analysis | [notebook](notebooks/en/02_workload_analysis.ipynb) | [defter](notebooks/tr/02_is_yuku_analizi.ipynb) |
| 3. Feature engineering | [notebook](notebooks/en/03_feature_engineering.ipynb) | [defter](notebooks/tr/03_ozellik_muhendisligi.ipynb) |
| 4. Runtime prediction models | [notebook](notebooks/en/04_runtime_prediction_models.ipynb) | [defter](notebooks/tr/04_calisma_zamani_tahmin_modelleri.ipynb) |
| 5. Scheduling, 32 GPUs | [notebook](notebooks/en/05_scheduler_evaluation_32_gpu.ipynb) | [defter](notebooks/tr/05_gorev_zamanlayici_degerlendirme_32_gpu.ipynb) |
| 5. Scheduling, 256 GPUs | [notebook](notebooks/en/05_scheduler_evaluation_256_gpu.ipynb) | [defter](notebooks/tr/05_gorev_zamanlayici_degerlendirme_256_gpu.ipynb) |

Copies for reading are in [reports/html](reports/html) and [reports/pdf](reports/pdf).

## Repository structure

```text
├── configs/      model search spaces and data paths
├── data/         Alibaba PAI sample and the processed job table
├── docs/         guide to reproducing the thesis
├── notebooks/    executed notebooks, English and Turkish
├── reports/      HTML and PDF copies of the notebooks
├── results/      metrics, trained models, figures and tables
├── scripts/      export, GPU placement and statistical test scripts
├── src/          features, models, tuning and cluster simulator
├── tests/        unit tests
└── thesis/latex/ LaTeX source of the thesis
```

## Scope and limitations

- **GPU placement.** The main experiments enforce CPU capacity only. Tables 6.5 and 6.6 repeat them with GPU capacity enforced as well. The categorical LSTM then leads the prediction-based policies on both clusters.
- **Fractional GPUs.** GPU requests are truncated to whole numbers.
- **Load.** Arrivals are accelerated tenfold, so the clusters are heavily loaded.
- **One workload.** All experiments use one sample of one trace. The link between rank correlation and scheduling gain is an observation on this workload, not a general law.

Section 7.4 of the thesis discusses the limitations in full.

## Citation

If you use this code or its results, please cite the thesis. GitHub also offers the reference under **Cite this repository**.

```bibtex
@mastersthesis{celebi2026multiparadigm,
  author  = {{\c{C}}elebi, Hasan U{\u{g}}ur},
  title   = {Multi-Paradigm Runtime Prediction and Heterogeneous Scheduling Optimization in Large-Scale {GPU} Clusters},
  school  = {Yeditepe University},
  address = {Istanbul, T{\"u}rkiye},
  year    = {2026},
  month   = sep,
  note    = {Y{\"O}K National Thesis Center, Thesis No. 1043622}
}
```

Please also cite the source of the data:

```bibtex
@inproceedings{weng2022mlaas,
  author    = {Weng, Qizhen and Xiao, Wencong and Yu, Yinghao and Wang, Wei and Wang, Cheng and He, Jian and Li, Yong and Zhang, Liping and Lin, Wei and Ding, Yu},
  title     = {{MLaaS} in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous {GPU} Clusters},
  booktitle = {19th USENIX Symposium on Networked Systems Design and Implementation (NSDI 22)},
  year      = {2022}
}
```

## License

The code is released under the [MIT License](LICENSE). The MIT License does not cover the trace files in `data/`, which come from the Alibaba Cluster Trace Program and are shared by Alibaba for research and study. See [data/README.md](data/README.md).

## Acknowledgements

This thesis was supervised by Assist. Prof. Dr. Onur Demir at Yeditepe University. We thank the Alibaba Cluster Trace Program for making the trace available.
