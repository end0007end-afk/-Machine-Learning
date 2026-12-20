"""ML-03: EEG Classification with Decision Tree (Bonn EEG Dataset)
Single clean script: Load -> Extract Features -> Train -> Evaluate -> Plot
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

DATA_DIR = os.path.join("data", "Dataset")
IMG_DIR = "images"
os.makedirs(IMG_DIR, exist_ok=True)


def extract_features(signal, fs=173.61):
    """สกัดคุณลักษณะ 16 ตัว (เชิงสถิติ + ย่านความถี่คลื่นสมอง)"""
    sig = np.asarray(signal, dtype=float)
    mean_v = float(np.mean(sig))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    psd = (np.abs(np.fft.rfft(sig)) ** 2) / len(sig)
    total_p = float(np.sum(psd)) + 1e-12
    return {
        "eeg_mean": mean_v,
        "eeg_std": float(np.std(sig)),
        "eeg_max": float(np.max(sig)),
        "eeg_min": float(np.min(sig)),
        "eeg_ptp": float(np.max(sig) - np.min(sig)),
        "eeg_rms": float(np.sqrt(np.mean(sig ** 2))),
        "eeg_iqr": float(np.percentile(sig, 75) - np.percentile(sig, 25)),
        "eeg_skew": float(skew(sig)),
        "eeg_kurtosis": float(kurtosis(sig)),
        "eeg_zcr": float(np.mean(np.diff(np.signbit(sig - mean_v)))),
        "eeg_energy": float(np.mean(sig ** 2)),
        "band_delta": float(np.sum(psd[(freqs >= 0.5) & (freqs < 4)]) / total_p),
        "band_theta": float(np.sum(psd[(freqs >= 4) & (freqs < 8)]) / total_p),
        "band_alpha": float(np.sum(psd[(freqs >= 8) & (freqs < 13)]) / total_p),
        "band_beta": float(np.sum(psd[(freqs >= 13) & (freqs < 30)]) / total_p),
        "band_gamma": float(np.sum(psd[(freqs >= 30) & (freqs <= 60)]) / total_p),
    }


def load_bonn_eeg():
    rows = []
    for label in sorted(os.listdir(DATA_DIR)):
        folder = os.path.join(DATA_DIR, label)
        if not os.path.isdir(folder):
            continue
        for fn in sorted(os.listdir(folder)):
            if fn.lower().endswith(".txt"):
                sig = np.loadtxt(os.path.join(folder, fn))
                feat = extract_features(sig)
                feat["label"] = label
                feat["binary"] = 1 if label == "S" else 0
                rows.append(feat)
    return pd.DataFrame(rows)


def main():
    # 1. โหลดข้อมูลและสกัดฟีเจอร์
    df = load_bonn_eeg()
    feature_cols = [c for c in df.columns if c not in ("label", "binary")]
    le = LabelEncoder().fit(["Z", "O", "N", "F", "S"])
    X = df[feature_cols]
    y_multi = le.transform(df["label"])
    y_bin = df["binary"].values

    # 2. แบ่ง Train/Test 80/20 และปรับสเกล
    X_tr, X_te, ym_tr, ym_te, yb_tr, yb_te = train_test_split(
        X, y_multi, y_bin, test_size=0.20, random_state=42, stratify=y_multi
    )
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    # 3. ฝึกโมเดล Decision Tree (แบบ 5 กลุ่ม และ 2 กลุ่ม)
    dt_multi = DecisionTreeClassifier(criterion="gini", max_depth=10, min_samples_split=10, random_state=42)
    dt_multi.fit(X_tr, ym_tr)
    pred_multi = dt_multi.predict(X_te)

    dt_bin = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
    dt_bin.fit(X_tr, yb_tr)
    pred_bin = dt_bin.predict(X_te)

    # 4. แสดงผลประเมิน
    print("=== 5-Class Decision Tree (Z, O, N, F, S) ===")
    print(f"Accuracy : {accuracy_score(ym_te, pred_multi):.4f}")
    print(f"Precision: {precision_score(ym_te, pred_multi, average='weighted'):.4f}")
    print(f"Recall   : {recall_score(ym_te, pred_multi, average='weighted'):.4f}")
    print(f"F1-Score : {f1_score(ym_te, pred_multi, average='weighted'):.4f}")

    print("
=== Binary Decision Tree (Seizure vs Non-Seizure) ===")
    print(f"Accuracy : {accuracy_score(yb_te, pred_bin):.4f}")
    print(f"Precision: {precision_score(yb_te, pred_bin):.4f}")
    print(f"Recall   : {recall_score(yb_te, pred_bin):.4f}")
    print(f"F1-Score : {f1_score(yb_te, pred_bin):.4f}")

    # 5. บันทึกกราฟ Confusion Matrix และ Decision Tree
    cm = confusion_matrix(ym_te, pred_multi)
    fig, ax = plt.subplots(figsize=(6.5, 5.4), dpi=180)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(le.classes_, fontweight="bold")
    ax.set_yticklabels(le.classes_, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Decision Tree (5-Class EEG)")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "confusion_matrix.png"), bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=180)
    plot_tree(dt_multi, max_depth=3, feature_names=feature_cols, class_names=list(le.classes_),
              filled=True, rounded=True, fontsize=8, ax=ax)
    ax.set_title("Decision Tree Structure (Top 3 Levels)")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "decision_tree.png"), bbox_inches="tight")
    plt.close()
    print("
Saved plots to images/")


if __name__ == "__main__":
    main()
