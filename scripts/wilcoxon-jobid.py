"""Recompute the Wilcoxon columns of Table 6.3 with job_id pairing.

The simulator writes result rows in dispatch order, which differs per policy,
so pairing FIFO and a policy by row position compares different jobs. This
script pairs on job_id and prints both, as a check on Table 6.3.

Usage:
    venv/bin/python scripts/wilcoxon-jobid.py <sim_jobs.parquet> [out.json]
"""
import sys, json, pandas as pd
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.simulation.multi_node_simulator import MultiNodeClusterSimulator, provision_heterogeneous_gpu_cluster
from src.simulation.scheduler_simulator import FIFOScheduler, SJFScheduler, SRFScheduler, SJFPredScheduler
from scipy import stats
KUME={"32":dict(n_high=2,n_mid=8,n_cpu=3),"256":dict(n_high=16,n_mid=64,n_cpu=24)}
HARITA={
 "SJF-Random Forest (Numeric)":"pred_rf_num","SJF-XGBoost (Numeric)":"pred_xgb_num","SJF-LightGBM (Numeric)":"pred_lgb_num",
 "SJF-Random Forest (Categorical)":"pred_rf_cat","SJF-XGBoost (Categorical)":"pred_xgb_cat","SJF-LightGBM (Categorical)":"pred_lgb_cat",
 "SJF-CNN (Numeric)":"pred_cnn","SJF-LSTM (Numeric)":"pred_lstm","SJF-CNN-LSTM (Numeric)":"pred_cnn_lstm",
 "SJF-CNN (Categorical)":"pred_cnn_cat","SJF-LSTM (Categorical)":"pred_lstm_cat","SJF-CNN-LSTM (Categorical)":"pred_cnn_lstm_cat",
 "SJF-CNN (Numeric Sequence)":"pred_cnn_num_seq","SJF-LSTM (Numeric Sequence)":"pred_lstm_num_seq","SJF-CNN-LSTM (Numeric Sequence)":"pred_hybrid_num_seq",
 "SJF-CNN (Categorical Sequence)":"pred_cnn_cat_seq","SJF-LSTM (Categorical Sequence)":"pred_lstm_cat_seq","SJF-CNN-LSTM (Categorical Sequence)":"pred_hybrid_cat_seq"}
if len(sys.argv) < 2:
    sys.exit(__doc__)
base=pd.read_parquet(sys.argv[1])
def kos(pol,kume):
    m=provision_heterogeneous_gpu_cluster(**KUME[kume]); j=base
    if pol=="FIFO": s=FIFOScheduler()
    elif pol=="SJF-Oracle": s=SJFScheduler()
    elif pol=="SRF (Heuristic)": s=SRFScheduler()
    else:
        j=base.copy(); j["predicted_runtime"]=j[HARITA[pol]]; s=SJFPredScheduler()
    return MultiNodeClusterSimulator(s,m).run(j)[["job_id","turnaround_time"]]
out=[]
for kume in ("32","256"):
    f=kos("FIFO",kume).rename(columns={"turnaround_time":"fifo"})
    for pol in ["SJF-Oracle","SRF (Heuristic)"]+list(HARITA):
        r=kos(pol,kume).rename(columns={"turnaround_time":"pol"})
        m=f.merge(r,on="job_id")
        wk,pk=stats.wilcoxon(m["fifo"].values,m["pol"].values,alternative="greater")
        a=f["fifo"].values; b=r["pol"].values; n=min(len(a),len(b))
        wp,pp=stats.wilcoxon(a[:n],b[:n],alternative="greater")
        out.append({"kume":kume,"politika":pol,"W_jobid":float(wk),"p_jobid":float(pk),
                    "W_konumsal":float(wp),"p_konumsal":float(pp),"n":int(len(m))})
        print(f"  {kume:>3s} {pol:36s} W {wk:14,.0f} p {pk:.3g}   (konumsal W {wp:14,.0f} p {pp:.3g})",flush=True)
json.dump(out,open(sys.argv[2] if len(sys.argv)>2 else "wilcoxon-jobid.json","w"),indent=2)
print("TAMAMLANDI",flush=True)
