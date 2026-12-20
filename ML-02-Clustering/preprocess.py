"""
preprocess.py — ขั้นตอนที่ 2: ทำความสะอาดข้อมูล คัดเลือกคุณลักษณะ และปรับมาตราส่วน
ขั้นตอนย่อย:
  1. ลบแถวซ้ำซ้อน (Drop Duplicates)
  2. คัดเลือกคุณลักษณะสัญญาณ EEG (EEG Emotion & Stress หรือ DEAP 32-channel)
  3. เติมค่าสูญหายด้วยค่ามัธยฐาน (Median Imputation)
  4. จำกัดค่าผิดปกติด้วยช่วงควอไทล์ (IQR Clipping)
  5. ปรับมาตราส่วนด้วย StandardScaler (Z-score: mean=0, std=1)

Input : results/eeg_raw.csv
Output: results/eeg_features.csv (คุณลักษณะหลังปรับสเกล + ป้ายกำกับถ้ามี)
        results/eeg_features_raw.csv (คุณลักษณะก่อนปรับสเกลสำหรับสรุป Cluster Profile)
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

OUT_DIR = "results"
IN_FILE = os.path.join(OUT_DIR, "eeg_raw.csv")
OUT_SCALED = os.path.join(OUT_DIR, "eeg_features.csv")
OUT_RAW_FEAT = os.path.join(OUT_DIR, "eeg_features_raw.csv")

EEG_STAT_COLS = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
TARGET_CANDIDATES = ["stress", "valence", "arousal", "label", "class"]
EXCLUDE_COLS = {
    "subject_id", "session_id", "id", "index", "time", "timestamp",
    "stress", "valence", "arousal", "label", "class",
}


def select_features_and_label(df: pd.DataFrame):
    # ตรวจสอบคอลัมน์ป้ายกำกับ (Ground Truth) สำหรับใช้ประเมินผลภายนอกใน Step 4
    target_col = None
    for col in TARGET_CANDIDATES:
        if col in df.columns:
            target_col = col
            break

    # คัดเลือกคุณลักษณะสัญญาณ EEG
    if all(c in df.columns for c in EEG_STAT_COLS):
        feature_cols = EEG_STAT_COLS.copy()
        if "age" in df.columns:
            feature_cols.append("age")
        print(f"Detected EEG Emotion & Stress schema -> features: {feature_cols}")
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c.lower() not in EXCLUDE_COLS]
        print(f"Detected multi-channel EEG schema -> {len(feature_cols)} numeric features")

    return feature_cols, target_col


def preprocess_pipeline(df: pd.DataFrame):
    df_clean = df.drop_duplicates().copy()
    feature_cols, target_col = select_features_and_label(df_clean)

    X = df_clean[feature_cols].copy()

    # เติมค่าสูญหายด้วยค่ามัธยฐาน
    missing_cnt = int(X.isnull().sum().sum())
    if missing_cnt > 0:
        X = X.fillna(X.median())
        print(f"Imputed {missing_cnt} missing values with Median")

    # จำกัดค่าผิดปกติด้วย IQR เพื่อลดผลกระทบจากสัญญาณรบกวน (Artifacts)
    q1 = X.quantile(0.25)
    q3 = X.quantile(0.75)
    iqr = q3 - q1
    X_clipped = X.clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr, axis=1)

    # ปรับมาตราส่วนด้วย StandardScaler (จำเป็นสำหรับอัลกอริทึมที่คำนวณระยะห่าง Euclidean)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_clipped),
        columns=feature_cols,
        index=X_clipped.index,
    )

    # แนบป้ายกำกับจริง (ถ้ามี) ไว้ในคอลัมน์ true_label เพื่อใช้ใน evaluation.py เท่านั้น
    if target_col is not None:
        le = LabelEncoder()
        X_scaled["true_label"] = le.fit_transform(df_clean[target_col].astype(str))
        X_scaled["true_label_name"] = df_clean[target_col].astype(str).values
        print(f"Attached Ground Truth '{target_col}' -> classes: {list(le.classes_)}")

    return X_scaled, X_clipped


def main():
    df = pd.read_csv(IN_FILE)
    X_scaled, X_clipped = preprocess_pipeline(df)
    X_scaled.to_csv(OUT_SCALED, index=False)
    X_clipped.to_csv(OUT_RAW_FEAT, index=False)
    print(f"Saved scaled features -> {OUT_SCALED} (shape: {X_scaled.shape})")
    print(f"Saved raw features    -> {OUT_RAW_FEAT}")


if __name__ == "__main__":
    main()
