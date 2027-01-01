"""GPU kısıtı altında tahmine dayalı politikalar.

Üç ağaç tabanlı kategorik model yüklenir, tahminleri üretilir ve SJF-Pred
politikaları hem mevcut hem GPU kısıtlı halde koşturulur. Torch gerekmez.
Teze ve deftere dokunmaz.
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, joblib
from src.feature_engineering import prepare_features_for_model
from src.simulation.multi_node_simulator import MultiNodeClusterSimulator, provision_heterogeneous_gpu_cluster
from src.simulation.scheduler_simulator import FIFOScheduler, SJFScheduler, SRFScheduler, SJFPredScheduler

KOK = str(Path(__file__).resolve().parents[1])
KUME = {"32": dict(n_high=2, n_mid=8, n_cpu=3), "256": dict(n_high=16, n_mid=64, n_cpu=24)}

# (etiket, model dosyasi, feature_mode)
MODELLER = [
    ("SJF-Random Forest (Categorical)", "rf_categorical.joblib",          "with_categorical_onehot"),
    ("SJF-XGBoost (Categorical)",       "xgb_categorical.joblib",         "with_categorical_onehot"),
    ("SJF-LightGBM (Categorical)",      "lgbm_categorical_native.joblib", "with_categorical"),
]

def hazirla():
    (job_df, _, X_test_num, *_ ) = prepare_features_for_model(
        dataset="main", time_unit="s", test_size=0.20, random_state=42, feature_mode="numeric_only")
    sj = job_df.loc[X_test_num.index].copy()
    for etiket, dosya, mode in MODELLER:
        (_, _, Xte, *_r) = prepare_features_for_model(
            dataset="main", time_unit="s", test_size=0.20, random_state=42, feature_mode=mode)
        if mode == "with_categorical":
            for c in Xte.columns:
                if str(Xte[c].dtype) == "object": Xte[c] = Xte[c].astype("category")
        m = joblib.load(f"{KOK}/results/models/{dosya}")
        sj[etiket] = m.predict(Xte.loc[sj.index])
        print(f"  yuklendi: {etiket}", flush=True)
    sj = sj.sort_values("arrival_time").reset_index(drop=True)
    t0 = sj["arrival_time"].min()
    sj["submit_time"] = (sj["arrival_time"] - t0).dt.total_seconds() * 0.1
    sj["runtime"] = sj["job_runtime"]
    return sj

def kos(jobs, kume, pol):
    m = provision_heterogeneous_gpu_cluster(**KUME[kume])
    if pol == "FIFO": s = FIFOScheduler()
    elif pol == "SJF-Oracle": s = SJFScheduler()
    elif pol == "SRF": s = SRFScheduler()
    else:
        jobs = jobs.copy(); jobs["predicted_runtime"] = jobs[pol]; s = SJFPredScheduler()
    r = MultiNodeClusterSimulator(s, m).run(jobs)
    return float(r["turnaround_time"].mean())

if __name__ == "__main__":
    base = hazirla()
    kis = base.copy(); kis["num_gpu"] = kis["gpu_demand"]
    pols = ["FIFO", "SJF-Oracle", "SRF"] + [e for e,_,_ in MODELLER]
    out = []
    for kume in ("32", "256"):
        fifo = {}
        for hal, jobs in (("mevcut", base), ("GPU kisitli", kis)):
            fifo[hal] = kos(jobs, kume, "FIFO")
        for pol in pols:
            satir = {"kume": kume, "politika": pol}
            for hal, jobs in (("mevcut", base), ("GPU kisitli", kis)):
                j = fifo[hal] if pol == "FIFO" else kos(jobs, kume, pol)
                satir[hal] = j
                satir[hal + "_kazanc"] = (fifo[hal] - j) / fifo[hal] * 100
            out.append(satir)
            print(f"  {kume:>3s} GPU | {pol:34s} | kazanc mevcut {satir['mevcut_kazanc']:6.2f}% -> kisitli {satir['GPU kisitli_kazanc']:6.2f}%", flush=True)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "gpu-tahminli-sonuc.json","w"), indent=2)
    print("\n=== SIRALAMA KARSILASTIRMASI ===", flush=True)
    for kume in ("32","256"):
        g=[x for x in out if x["kume"]==kume and x["politika"]!="FIFO"]
        a=sorted(g, key=lambda x:-x["mevcut_kazanc"]); b=sorted(g, key=lambda x:-x["GPU kisitli_kazanc"])
        print(f"  {kume} GPU mevcut sira : " + " > ".join(x["politika"].replace("SJF-","") for x in a), flush=True)
        print(f"  {kume} GPU kisitli sira: " + " > ".join(x["politika"].replace("SJF-","") for x in b), flush=True)
