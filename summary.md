# Summary Proyek UAS — Wholesale Customer Analytics (Streamlit)

## Identitas Kelompok
- **Shultonnul Arifin** (`241011402316`)
- **Muhammad Arief Setiawan** (`241011401510`)
- **Kelas:** `05TPLE012` — Teknik Informatika UNPAM
- **Dataset:** UCI Wholesale Customers (`data/Wholesale_customers.csv` — 440 baris x 8 kolom)

## Arsitektur 3 Kelompok Navigasi (8 Halaman)
- `app.py`: Entrypoint `st.navigation` (3 kelompok: *Pengantar*, *Pengolahan & Model*, *Penerapan*).
- `pages/01_beranda.py`: Ringkasan KPI, alur CRISP-DM, komposisi data, kamus kolom, identitas tim.
- `pages/02_eda.py`: Audit kualitas data, statistik deskriptif, distribusi + `log1p`, korelasi Pearson, outlier IQR.
- `pages/03_preprocessing_pca.py`: Pipeline bebas *data leakage*, efek `StandardScaler`, PCA Scree Plot & loadings.
- `pages/04_kmeans.py`: Segmentasi K-Means (`K=2..8`), metrik Silhouette/DBI/CHS, PCA 2D, Elbow curve, unduh CSV.
- `pages/05_klasifikasi.py`: Benchmark 6 model (Stratified 5-Fold CV), evaluasi detail + threshold slider, Confusion Matrix, Kurva ROC, Feature Importance.
- `pages/06_prediksi_tunggal.py`: Prediksi satu pelanggan dengan tombol *preset* (`Contoh Horeca`, `Contoh Retail`, `Median`) & perbandingan 6 model.
- `pages/07_prediksi_massal.py`: Prediksi massal CSV (upload / 20 baris contoh / template CSV) + evaluasi otomatis & unduh hasil.
- `pages/08_kesimpulan.py`: Ringkasan temuan, perbandingan 6 model, saran bisnis, dan keterbatasan.
- `src/data_utils.py`, `src/modeling.py`, `src/ui_helpers.py`: Utilitas data, pipeline ML, dan helper UI.
