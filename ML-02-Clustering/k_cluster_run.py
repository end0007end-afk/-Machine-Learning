"""
k_cluster_run.py — สคริปต์หลักสำหรับรันทุกขั้นตอนของ Pipeline การจัดกลุ่มข้อมูล EEG
รายวิชา: 04-624-201 Machine Learning (ML-02-Clustering)

ลำดับการทำงาน:
  Step 1: load_data.py   -> results/eeg_raw.csv
  Step 2: preprocess.py  -> results/eeg_features.csv
  Step 3: k_mean.py      -> results/cluster_result.csv, results/elbow_data.csv
  Step 4: evaluation.py  -> results/evaluation.csv
  Step 5: tune_kmean.py  -> results/tuning_kmean.csv
  Step 6: plot_result.py -> figures/*.png
"""

import subprocess
import sys

STEPS = [
    "load_data.py",
    "preprocess.py",
    "k_mean.py",
    "evaluation.py",
    "tune_kmean.py",
    "plot_result.py",
]


def main():
    for step in STEPS:
        print("\n" + "=" * 12, step, "=" * 12)
        subprocess.run([sys.executable, step], check=True)

    print("\nDone! See results/ (csv) and figures/ (png)")


if __name__ == "__main__":
    main()
