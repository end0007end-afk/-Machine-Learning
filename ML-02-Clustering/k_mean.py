"""
k_mean.py — ขั้นตอนที่ 3: Elbow Method, การจัดกลุ่มด้วย K-Means และลดมิติด้วย PCA
ขั้นตอนย่อย:
  1. คำนวณ Inertia (WCSS) และ Silhouette Score สำหรับ k = 2..8 (Elbow Method)
  2. ฝึกแบบจำลอง K-Means ทั้งแบบ K_MAIN = 3 (เช่น Low/Medium/High Stress)
     และแบบ K_BINARY = 2 (เช่น Low vs High Stress) รวมถึง Hierarchical (Ward)
  3. ลดมิติด้วย PCA เหลือ 2 มิติ (PC1, PC2) เพื่อนำไปวาดกราฟใน plot_result.py

Input : results/eeg_features.csv
Output: results/elbow_data.csv
        results/cluster_result.csv
"""

import os
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"
IN_FILE = os.path.join(OUT_DIR, "eeg_features.csv")
OUT_ELBOW = os.path.join(OUT_DIR, "elbow_data.csv")
OUT_CLUSTER = os.path.join(OUT_DIR, "cluster_result.csv")

K_RANGE = range(2, 9)
K_MAIN = 3
K_BINARY = 2
N_INIT = 10
RANDOM_STATE = 42


def load_features():
    df = pd.read_csv(IN_FILE)
    meta_cols = [c for c in ["true_label", "true_label_name"] if c in df.columns]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    return df, feature_cols, meta_cols


def run_elbow_method(X):
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        rows.append({"k": k, "inertia": round(float(km.inertia_), 4), "silhouette": round(float(sil), 4)})
        print(f"  k = {k} | WCSS (Inertia) = {km.inertia_:10.2f} | Silhouette = {sil:.4f}")
    return pd.DataFrame(rows)


def main():
    df, feature_cols, meta_cols = load_features()
    X = df[feature_cols].values

    print("Running Elbow Method (k = 2..8):")
    elbow_df = run_elbow_method(X)
    elbow_df.to_csv(OUT_ELBOW, index=False)
    print(f"Saved elbow data -> {OUT_ELBOW}")

    # ฝึกแบบจำลอง K-Means หลัก (k=3), K-Means แบบ 2 กลุ่ม (k=2) และ Hierarchical Ward (k=3)
    km_main = KMeans(n_clusters=K_MAIN, n_init=N_INIT, random_state=RANDOM_STATE)
    km_bin = KMeans(n_clusters=K_BINARY, n_init=N_INIT, random_state=RANDOM_STATE)
    agg_main = AgglomerativeClustering(n_clusters=K_MAIN, linkage="ward")

    # ลดมิติเป็น 2 มิติด้วย PCA เพื่อใช้แสดงผล
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    print(
        f"PCA explained variance: PC1={pca.explained_variance_ratio_[0]*100:.2f}%, "
        f"PC2={pca.explained_variance_ratio_[1]*100:.2f}%"
    )

    out_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "cluster_k3": km_main.fit_predict(X),
        "cluster_k2": km_bin.fit_predict(X),
        "cluster_ward_k3": agg_main.fit_predict(X),
    })

    for col in meta_cols:
        out_df[col] = df[col].values

    out_df.to_csv(OUT_CLUSTER, index=False)
    print(f"Saved cluster results -> {OUT_CLUSTER}")


if __name__ == "__main__":
    main()
