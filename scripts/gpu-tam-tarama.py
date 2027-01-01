"""GPU capacity ablation: 21 policies, two clusters, constraint off and on.

Records mean JCT, mean waiting time and P95 waiting time for every run. The
output is the source of Tables 6.5 and 6.6 in Chapter 6.

The scheduling experiments of the thesis enforce CPU capacity at placement. The
job table the NB05 notebooks build carries ``gpu_demand`` but no ``num_gpu``
column, and ``MultiNodeClusterSimulator`` reads the GPU request as
``row.get("num_gpu", 0)``, so the GPU check in ``Machine.can_fit`` never binds.
The constrained condition below adds that column and changes nothing else.

Usage:
    venv/bin/python scripts/gpu-tam-tarama.py <sim_jobs.parquet> [out.json]

The parquet file is the ``sim_jobs`` table with every ``pred_*`` column, saved
from cells 0-20 of notebooks/en/05_scheduler_evaluation_32_gpu.ipynb.
"""
import sys, json
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))

import pandas as pd
from src.simulation.multi_node_simulator import (
    MultiNodeClusterSimulator, provision_heterogeneous_gpu_cluster)
from src.simulation.scheduler_simulator import (
    FIFOScheduler, SJFScheduler, SRFScheduler, SJFPredScheduler)

KUME = {"32": dict(n_high=2, n_mid=8, n_cpu=3),
        "256": dict(n_high=16, n_mid=64, n_cpu=24)}

HARITA = {
    "SJF-Random Forest (Numeric)": "pred_rf_num",
    "SJF-XGBoost (Numeric)": "pred_xgb_num",
    "SJF-LightGBM (Numeric)": "pred_lgb_num",
    "SJF-Random Forest (Categorical)": "pred_rf_cat",
    "SJF-XGBoost (Categorical)": "pred_xgb_cat",
    "SJF-LightGBM (Categorical)": "pred_lgb_cat",
    "SJF-CNN (Numeric)": "pred_cnn",
    "SJF-LSTM (Numeric)": "pred_lstm",
    "SJF-CNN-LSTM (Numeric)": "pred_cnn_lstm",
    "SJF-CNN (Categorical)": "pred_cnn_cat",
    "SJF-LSTM (Categorical)": "pred_lstm_cat",
    "SJF-CNN-LSTM (Categorical)": "pred_cnn_lstm_cat",
    "SJF-CNN (Numeric Sequence)": "pred_cnn_num_seq",
    "SJF-LSTM (Numeric Sequence)": "pred_lstm_num_seq",
    "SJF-CNN-LSTM (Numeric Sequence)": "pred_hybrid_num_seq",
    "SJF-CNN (Categorical Sequence)": "pred_cnn_cat_seq",
    "SJF-LSTM (Categorical Sequence)": "pred_lstm_cat_seq",
    "SJF-CNN-LSTM (Categorical Sequence)": "pred_hybrid_cat_seq",
}


def kos(jobs, kume, pol):
    machines = provision_heterogeneous_gpu_cluster(**KUME[kume])
    if pol == "FIFO":
        sched = FIFOScheduler()
    elif pol == "SJF-Oracle":
        sched = SJFScheduler()
    elif pol == "SRF (Heuristic)":
        sched = SRFScheduler()
    else:
        jobs = jobs.copy()
        jobs["predicted_runtime"] = jobs[HARITA[pol]]
        sched = SJFPredScheduler()
    r = MultiNodeClusterSimulator(sched, machines).run(jobs)
    return dict(jct=float(r["turnaround_time"].mean()),
                bekleme=float(r["waiting_time"].mean()),
                p95=float(r["waiting_time"].quantile(0.95)),
                n=int(len(r)))


def main(parquet, out):
    base = pd.read_parquet(parquet)
    eksik = [k for k, v in HARITA.items() if v not in base.columns]
    if eksik:
        print("missing prediction columns:", eksik, flush=True)
    # the one line that turns the GPU check on
    kis = base.copy()
    kis["num_gpu"] = kis["gpu_demand"]

    pols = ["FIFO", "SJF-Oracle", "SRF (Heuristic)"] + \
           [k for k in HARITA if HARITA[k] in base.columns]
    sonuc = []
    for kume in ("32", "256"):
        fifo = {hal: kos(j, kume, "FIFO")
                for hal, j in (("kapali", base), ("acik", kis))}
        for pol in pols:
            satir = {"kume": kume, "politika": pol}
            for hal, jobs in (("kapali", base), ("acik", kis)):
                r = fifo[hal] if pol == "FIFO" else kos(jobs, kume, pol)
                satir[f"{hal}_jct"] = r["jct"]
                satir[f"{hal}_bekleme"] = r["bekleme"]
                satir[f"{hal}_p95"] = r["p95"]
                satir[f"{hal}_n"] = r["n"]
                satir[f"{hal}_kazanc"] = (fifo[hal]["jct"] - r["jct"]) / fifo[hal]["jct"] * 100
            sonuc.append(satir)
            print(f"  {kume:>3s} | {pol:36s} | gain {satir['kapali_kazanc']:6.2f} -> "
                  f"{satir['acik_kazanc']:6.2f}  P95 {satir['kapali_p95']:9,.0f} -> "
                  f"{satir['acik_p95']:9,.0f}", flush=True)
    json.dump(sonuc, open(out, "w"), indent=2)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "gpu-ablasyon-sonuc.json")
