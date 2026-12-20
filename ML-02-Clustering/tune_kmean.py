"""
tune_kmean.py — ขั้นตอนที่ 5: ปรับจูนพารามิเตอร์ของ K-Means
ทดสอบการเปลี่ยนแปลงค่า:
  - n_clusters (k = 2, 3, 4, 5)
  - init ('k-means++' vs 'random')
  - n_init (10 vs 30)

Input : results/eeg_features.csv
Output: results/tuning_kmean.csv
"""

import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

OUT_DIR = "results"
IN_FILE = os.path.join(OUT_DIR, "eeg_features.csv")
OUT_TUNE = os.path.join(OUT_DIR, "tuning_kmean.csv")

K_LIST = [2, 3, 4, 5]
INIT_METHODS = ["k-means++", "random"]
N_INIT_LIST = [10, 30]
RANDOM_STATE = 42


def main():
    df = pd.read_csv(IN_FILE)
    meta_cols = [c for c in ["true_label", "true_label_name"] if c in df.columns]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    X = df[feature_cols].values

    rows = []
    for k in K_LIST:
        for init_method in INIT_METHODS:
            for n_init in N_INIT_LIST:
                km = KMeans(
                    n_clusters=k,
                    init=init_method,
                    n_init=n_init,
                    random_state=RANDOM_STATE,
                )
                labels = km.fit_predict(X)
                rows.append({
                    "k": k,
                    "init": init_method,
                    "n_init": n_init,
                    "inertia": round(float(km.inertia_), 4),
                    "silhouette": round(float(silhouette_score(X, labels)), 4),
                    "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
                })

    tune_df = pd.DataFrame(rows).sort_values(by="silhouette", ascending=False)
    tune_df.to_csv(OUT_TUNE, index=False)

    print("Top 5 K-Means Hyperparameter Configurations:")
    print(tune_df.head(5).to_string(index=False))
    print(f"\nSaved tuning results -> {OUT_TUNE}")


if __name__ == "__main__":
    main()
