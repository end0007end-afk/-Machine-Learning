"""
plot_result.py — ขั้นตอนที่ 6: อ่านผลลัพธ์จาก results/*.csv เพื่อสร้างกราฟ PNG ใน figures/
Input : results/elbow_data.csv, results/cluster_result.csv,
        results/eeg_features_raw.csv, results/tuning_kmean.csv
Output: figures/elbow_silhouette.png
        figures/pca_clusters.png
        figures/cluster_profile.png
        figures/tuning_comparison.png
"""

import os
import matplotlib.pyplot as plt
import pandas as pd

RES_DIR = "results"
FIG_DIR = "figures"


def plot_elbow_and_silhouette():
    df = pd.read_csv(os.path.join(RES_DIR, "elbow_data.csv"))
    best_idx = df["silhouette"].idxmax()
    best_k = int(df.loc[best_idx, "k"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(df["k"], df["inertia"], marker="o", color="#1E3A5F", linewidth=2)
    axes[0].set_title("Elbow Method (WCSS / Inertia)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(df["k"], df["silhouette"], marker="s", color="#0F766E", linewidth=2)
    axes[1].axvline(best_k, color="#DC2626", linestyle="--", label=f"Best k = {best_k}")
    axes[1].set_title("Silhouette Score by k", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "elbow_silhouette.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved -> {out_path}")


def plot_pca_clusters():
    df = pd.read_csv(os.path.join(RES_DIR, "cluster_result.csv"))
    models = [
        ("K-Means (k=3)", "cluster_k3"),
        ("K-Means (k=2)", "cluster_k2"),
        ("Hierarchical Ward (k=3)", "cluster_ward_k3"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (title, col) in zip(axes, models):
        sc = ax.scatter(df["PC1"], df["PC2"], c=df[col], cmap="viridis", alpha=0.75, s=26, edgecolors="white", linewidth=0.3)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.colorbar(sc, ax=ax, label="Cluster")

    plt.suptitle("EEG Clustering Visualization (2D PCA)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "pca_clusters.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out_path}")


def plot_cluster_profile():
    raw_df = pd.read_csv(os.path.join(RES_DIR, "eeg_features_raw.csv"))
    res_df = pd.read_csv(os.path.join(RES_DIR, "cluster_result.csv"))
    raw_df["Cluster"] = res_df["cluster_k3"].values

    means = raw_df.groupby("Cluster").mean()
    means_norm = (means - means.min()) / (means.max() - means.min() + 1e-9)

    ax = means_norm.T.plot(kind="bar", figsize=(9.5, 4.5), colormap="Set2", edgecolor="black", linewidth=0.5)
    ax.set_title("Normalized EEG Feature Profile by Cluster (K-Means k=3)", fontsize=12, fontweight="bold")
    ax.set_xlabel("EEG Features")
    ax.set_ylabel("Normalized Mean (0 - 1)")
    ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "cluster_profile.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved -> {out_path}")


def plot_tuning_comparison():
    df = pd.read_csv(os.path.join(RES_DIR, "tuning_kmean.csv"))
    pivot = df[df["n_init"] == 10].pivot(index="k", columns="init", values="silhouette")

    ax = pivot.plot(kind="bar", figsize=(7.5, 4.2), color=["#1E3A5F", "#0F766E"], edgecolor="black", linewidth=0.5)
    ax.set_title("K-Means Tuning: k-means++ vs random (n_init=10)", fontsize=12, fontweight="bold", pad=28)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_ylim(0, pivot.values.max() * 1.18)
    ax.legend(title=None, bbox_to_anchor=(0.5, 1.02), loc="lower center", ncol=2, frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=0)
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "tuning_comparison.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved -> {out_path}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    plot_elbow_and_silhouette()
    plot_pca_clusters()
    plot_cluster_profile()
    plot_tuning_comparison()


if __name__ == "__main__":
    main()
