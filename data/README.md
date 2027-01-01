# Data

## Source

The experiments use the 100,000-job sample of the Alibaba PAI GPU trace (`cluster-trace-gpu-v2020`). The trace was recorded in July and August 2020 on a production cluster with over 6,500 GPUs. Alibaba distributes the sample with the simulator of the trace:

- Trace: <https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020>
- Sample file: [`simulator/traces/pai/pai_job_no_estimate_100K.csv`](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020/simulator/traces/pai)
- Paper: Weng et al., *MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters*, NSDI 2022

## Files

| File | Rows | Content |
|:--|--:|:--|
| `alibaba_cluster_trace/pai_job_no_estimate_100K.csv` | 100,000 | Original sample |
| `processed/100k_job_with_utilization_full.csv` | 82,184 | Cleaned job table with cluster load at arrival, written by `notebooks/en/00_data_preparation.ipynb` |

## Terms of use

The trace belongs to Alibaba Group. The [Alibaba Cluster Trace Program](https://github.com/alibaba/clusterdata) allows its use for research and study. The MIT License of this repository does not apply to it. Please cite Weng et al. when you use the data.
