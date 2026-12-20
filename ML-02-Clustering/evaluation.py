"""
evaluation.py — ขั้นตอนที่ 4: คำนวณตัวชี้วัดประสิทธิภาพการจัดกลุ่ม
ตัวชี้วัดที่คำนวณ:
  - Internal Metrics : Silhouette Score, Davies-Bouldin Index (DBI), Calinski-Harabasz Index (CHI)
  - External Metrics : ARI, NMI, Purity, Accuracy, Precision, Recall, F1-score (เมื่อมี true_label)

Input : results/eeg_features.csv, results/cluster_result.csv
Output: results/evaluation.csv
"""

import os
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    silhouette_score,
)

OUT_DIR = "results"
FEAT_FILE = os.path.join(OUT_DIR, "eeg_features.csv")
CLUSTER_FILE = os.path.join(OUT_DIR, "cluster_result.csv")
OUT_EVAL = os.path.join(OUT_DIR, "evaluation.csv")


def compute_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """คำนวณค่า Purity ของการจัดกลุ่มเทียบกับป้ายกำกับจริง"""
    total = len(y_true)
    correct = 0
    for c in np.unique(y_pred):
        mask = y_pred == c
        counts = np.bincount(y_true[mask].astype(int))
        correct += int(np.max(counts))
    return correct / total if total > 0 else 0.0


def map_clusters_hungarian(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """จับคู่หมายเลขกลุ่มกับป้ายกำกับจริงด้วย Hungarian Algorithm"""
    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    cost = np.zeros((len(clusters), len(classes)), dtype=int)
    for i, c in enumerate(clusters):
        for j, cls in enumerate(classes):
            cost[i, j] = -int(np.sum((y_pred == c) & (y_true == cls)))
    r_ind, c_ind = linear_sum_assignment(cost)
    mapping = {clusters[r]: classes[c] for r, c in zip(r_ind, c_ind)}
    return np.array([mapping.get(lbl, -1) for lbl in y_pred])


def evaluate_model(name: str, X: np.ndarray, labels: np.ndarray, y_true=None) -> dict:
    row = {
        "Model": name,
        "Num_Clusters": len(np.unique(labels)),
        "Silhouette": round(float(silhouette_score(X, labels)), 4),
        "Davies_Bouldin": round(float(davies_bouldin_score(X, labels)), 4),
        "Calinski_Harabasz": round(float(calinski_harabasz_score(X, labels)), 2),
    }

    if y_true is not None:
        row["ARI"] = round(float(adjusted_rand_score(y_true, labels)), 4)
        row["NMI"] = round(float(normalized_mutual_info_score(y_true, labels)), 4)
        row["Purity"] = round(float(compute_purity(y_true, labels)), 4)

        mapped = map_clusters_hungarian(y_true, labels)
        valid = mapped != -1
        row["Accuracy"] = round(float(accuracy_score(y_true[valid], mapped[valid])), 4)
        row["Precision"] = round(float(precision_score(y_true[valid], mapped[valid], average="weighted", zero_division=0)), 4)
        row["Recall"] = round(float(recall_score(y_true[valid], mapped[valid], average="weighted", zero_division=0)), 4)
        row["F1_Score"] = round(float(f1_score(y_true[valid], mapped[valid], average="weighted", zero_division=0)), 4)

    return row


def main():
    feat_df = pd.read_csv(FEAT_FILE)
    res_df = pd.read_csv(CLUSTER_FILE)

    meta_cols = [c for c in ["true_label", "true_label_name"] if c in feat_df.columns]
    feature_cols = [c for c in feat_df.columns if c not in meta_cols]
    X = feat_df[feature_cols].values
    y_true = res_df["true_label"].values if "true_label" in res_df.columns else None

    models = [
        ("K-Means (k=3)", res_df["cluster_k3"].values),
        ("K-Means (k=2)", res_df["cluster_k2"].values),
        ("Hierarchical Ward (k=3)", res_df["cluster_ward_k3"].values),
    ]

    eval_rows = [evaluate_model(name, X, lbls, y_true) for name, lbls in models]
    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(OUT_EVAL, index=False)

    print(eval_df.to_string(index=False))
    print(f"\nSaved evaluation table -> {OUT_EVAL}")


if __name__ == "__main__":
    main()
