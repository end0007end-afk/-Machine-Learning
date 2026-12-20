# ML-02-Clustering: การจัดกลุ่มข้อมูลคลื่นไฟฟ้าสมอง (EEG Clustering)

โปรเจกต์นี้เป็นส่วนหนึ่งของรายวิชา **04-624-201 Machine Learning** ภาควิชาวิศวกรรมคอมพิวเตอร์ คณะวิศวกรรมศาสตร์ มหาวิทยาลัยเทคโนโลยีราชมงคลธัญบุรี (RMUTT) ออกแบบโครงสร้างแบบ **Modular Pipeline 6 ขั้นตอน** (ตามแนวทาง `ML-02-Clustering`) เพื่อศึกษาการทำงาน การเตรียมข้อมูล การฝึกแบบจำลอง การปรับจูน และการประเมินผลของอัลกอริทึม **Clustering** กับข้อมูลสัญญาณคลื่นไฟฟ้าสมอง (**Electroencephalography: EEG**)

## ชุดข้อมูลที่ใช้ในการทดลอง (Dataset)

- **ชุดข้อมูลจริงที่ใช้รัน**: [EEG Emotion & Stress Recognition Dataset (Kaggle)](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) (`data/eeg_dataset.csv`, จำนวน **2,000 แถว × 12 คอลัมน์**, ค่าสูญหาย 0 ค่า)
- **คุณลักษณะนำเข้า (Features)**: `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`, `age` (ปรับมาตราส่วนด้วย `StandardScaler` และจำกัด Outlier ด้วย IQR)
- **ป้ายกำกับสำหรับประเมินผลภายนอก (Ground Truth)**: `stress` (3 ระดับ: `0`, `1`, `2`)
- *(รองรับชุดข้อมูล [DEAP EEG Dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) แบบ 32 แชนเนลด้วยเช่นกัน)*

## โครงสร้างโฟลเดอร์และไฟล์ (Project Structure)

```text
ML-02-Clustering/
├── data/
│   └── eeg_dataset.csv          # ชุดข้อมูลจริงจาก Kaggle (2,000 ตัวอย่าง)
├── results/                     # ตารางผลลัพธ์ .csv จากทุกขั้นตอน
│   ├── eeg_raw.csv
│   ├── eeg_features.csv
│   ├── eeg_features_raw.csv
│   ├── elbow_data.csv
│   ├── cluster_result.csv
│   ├── evaluation.csv
│   └── tuning_kmean.csv
├── figures/                     # รูปภาพผังงานและกราฟผลลัพธ์ .png ทั้งหมด
│   ├── flowchart.png
│   ├── elbow_silhouette.png
│   ├── pca_clusters.png
│   ├── cluster_profile.png
│   └── tuning_comparison.png
├── k_cluster_run.py             # สคริปต์หลักสั่งรันทั้ง 6 ขั้นตอนตามลำดับ
├── load_data.py                 # Step 1: โหลดข้อมูลดิบ
├── preprocess.py                # Step 2: ทำความสะอาดข้อมูลและปรับสเกล
├── k_mean.py                    # Step 3: Elbow Method, K-Means, Ward และ PCA 2D
├── evaluation.py                # Step 4: คำนวณตัวชี้วัดภายในและภายนอก
├── tune_kmean.py                # Step 5: ปรับจูนพารามิเตอร์ K-Means
├── plot_result.py               # Step 6: สร้างกราฟทั้งหมดลง figures/
├── requirements.txt
└── README.md
```

## ผังงานขั้นตอนการทำงาน (Flowchart)

![EEG Clustering Flowchart](figures/flowchart.png)

## วิธีการติดตั้งและใช้งาน (Installation & Usage)

```bash
pip install -r requirements.txt
python k_cluster_run.py
```

## สรุปผลการทดลองจริง (Experimental Results)

### 1. การหาจำนวนกลุ่มที่เหมาะสม (Elbow Method & Silhouette Score)

![Elbow and Silhouette](figures/elbow_silhouette.png)

- ค่า Inertia (WCSS) ลดลงอย่างต่อเนื่องจาก `8,428.18` (ที่ `k=2`) เหลือ `5,003.86` (ที่ `k=8`)
- ค่า Silhouette Score สูงสุดอยู่ที่ `k = 4` (`0.1579`) รองลงมาคือ `k = 6` (`0.1558`) และ `k = 2` (`0.1518`)

### 2. ตารางเปรียบเทียบประสิทธิภาพแบบจำลอง (`results/evaluation.csv`)

| Model | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI | NMI | Purity | Accuracy | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K-Means (k=3)** | 3 | 0.1504 | **1.8813** | 351.52 | -0.0009 | 0.0002 | 0.3495 | 0.3405 | 0.3391 |
| **K-Means (k=2)** | 2 | **0.1518** | 2.2172 | **372.62** | -0.0003 | 0.0004 | 0.3495 | **0.3455** | 0.2777 |
| **Hierarchical Ward (k=3)** | 3 | 0.0865 | 2.2244 | 240.03 | -0.0005 | **0.0006** | **0.3500** | 0.3425 | 0.3312 |

### 3. แผนภาพการกระจายกลุ่มใน 2 มิติ (PCA) และโปรไฟล์คุณลักษณะ

![PCA Clusters](figures/pca_clusters.png)

![Cluster Profile](figures/cluster_profile.png)

### 4. การปรับจูนพารามิเตอร์ K-Means (`results/tuning_kmean.csv`)

![K-Means Tuning](figures/tuning_comparison.png)

- ค่าที่ให้ Silhouette Score สูงสุดจากการปรับจูนคือ `k = 4`, `init = 'k-means++'`, `n_init = 30` (Inertia = `6,605.51`, Silhouette = `0.1579`, Davies-Bouldin = `1.6714`)

## อภิปรายผลและข้อจำกัด
- ในเชิงโครงสร้างกลุ่ม (Internal Metrics) **K-Means** ให้ค่า Silhouette (`0.1504–0.1518`) และ Davies-Bouldin (`1.8813`) ดีกว่า Hierarchical Ward (`0.0865` และ `2.2244`) อย่างชัดเจน และแยกกลุ่มตามลักษณะเด่นของสัญญาณได้ชัดเจน (เช่น กลุ่มที่มี `eeg_std`/`eeg_max` สูง เทียบกับกลุ่มที่มี `eeg_mean`/`eeg_min` สูง)
- ค่า External Metrics (`ARI ≈ 0`, `Purity ≈ 0.35` สำหรับ 3 คลาส) สะท้อนข้อจำกัดสำคัญว่าการใช้ค่าสถิติสรุปรวมของ EEG เพียง 4 ค่า (`mean`, `std`, `max`, `min`) ยังไม่เพียงพอที่จะแยกป้ายกำกับความเครียดแบบ Unsupervised ได้ตรงทั้งหมด หากต้องการเพิ่มความแม่นยำควรสกัดคุณลักษณะในโดเมนความถี่เพิ่มเติม (เช่น Power Spectral Density ของคลื่น Alpha, Beta, Theta, Gamma)
