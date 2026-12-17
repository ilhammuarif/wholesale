# Wholesale Customer Analytics & Channel Prediction

Aplikasi web Streamlit untuk **Exploratory Data Analysis (EDA)**, **Segmentasi Pelanggan (K-Means Clustering)**, dan **Klasifikasi Kanal Pelanggan (CRISP-DM)** pada dataset **UCI Wholesale Customers**.

## Tim Penyusun (Kelas 05TPLE012 — Teknik Informatika UNPAM)
- **Shultonnul Arifin** (`241011402316`)
- **Muhammad Arief Setiawan** (`241011401510`)

## Fitur Utama
- **Dashboard:** Ringkasan dataset, total pengeluaran per kategori, komposisi kanal (Horeca vs Retail), dan pratinjau data.
- **Exploratory Data Analysis (EDA):** Statistik deskriptif, distribusi dengan opsi transformasi `log1p`, matriks korelasi Pearson, dan deteksi outlier metode IQR.
- **Segmentasi K-Means:** Pemilihan jumlah cluster (`K = 2..8`), metrik Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score, visualisasi PCA 2D, kurva Elbow, profil & rekomendasi bisnis, serta unduh CSV hasil segmentasi.
- **Klasifikasi Channel (CRISP-DM):**
  - Benchmark **6 model kandidat** (*Random Forest Tuned, SVC RBF, HistGradientBoosting, KNN, Logistic Regression L2, Gaussian Naive Bayes*) menggunakan **Stratified 5-Fold Cross-Validation**.
  - Evaluasi metrik lengkap: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, Kurva ROC, dan Feature Importance.
  - Simulasi prediksi interaktif untuk pelanggan baru.

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Buka [Streamlit Community Cloud](https://share.streamlit.io/) dan login dengan GitHub.
2. Pilih **Create app** -> pilih repository ini, branch `main`, dan main file path `app.py`.
3. Klik **Deploy** dan tunggu proses build selesai.
4. Salin URL aplikasi yang aktif untuk dikumpulkan.
