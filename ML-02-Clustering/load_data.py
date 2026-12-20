"""
load_data.py — ขั้นตอนที่ 1: โหลดชุดข้อมูล EEG จาก Kaggle และตรวจสอบเบื้องต้น
Input : data/*.csv (เช่น data/eeg_emotion_stress.csv หรือ data/features_raw.csv)
Output: results/eeg_raw.csv
"""

import glob
import os
import sys
import pandas as pd

DATA_DIR = "data"
OUT_DIR = "results"
OUT_FILE = os.path.join(OUT_DIR, "eeg_raw.csv")


def find_input_csv() -> str:
    """ค้นหาไฟล์ CSV ภายในโฟลเดอร์ data/ อัตโนมัติ"""
    preferred = [
        os.path.join(DATA_DIR, "eeg_emotion_stress.csv"),
        os.path.join(DATA_DIR, "features_raw.csv"),
    ]
    for path in preferred:
        if os.path.exists(path):
            return path

    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    if csv_files:
        return csv_files[0]

    print("[Error] ไม่พบไฟล์ .csv ในโฟลเดอร์ data/")
    print("กรุณาดาวน์โหลดชุดข้อมูล EEG จาก Kaggle แล้ววางไว้ใน data/:")
    print("  1) https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset")
    print("  2) https://www.kaggle.com/datasets/samnikolas/eeg-dataset")
    sys.exit(1)


def load_raw_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print(f"Loaded dataset : {csv_path}")
    print(f"Shape          : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Columns        : {list(df.columns[:10])}" + (" ..." if df.shape[1] > 10 else ""))
    print(f"Missing values : {int(df.isnull().sum().sum())}")
    return df


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = find_input_csv()
    df = load_raw_data(csv_path)
    df.to_csv(OUT_FILE, index=False)
    print(f"Saved raw dataset -> {OUT_FILE}")


if __name__ == "__main__":
    main()
