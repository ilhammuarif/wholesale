# Summary Proyek UAS — Wholesale Customer Analytics (Streamlit)

## Identitas Kelompok
- **Shultonnul Arifin** (`241011402316`)
- **Muhammad Arief Setiawan** (`241011401510`)
- **Kelas:** `05TPLE012` — Teknik Informatika UNPAM
- **Dataset:** UCI Wholesale Customers (`data/Wholesale_customers.csv` — 440 baris x 8 kolom)

## Arsitektur & Berkas Proyek
- `app.py`: Antarmuka utama Streamlit (5 halaman: Dashboard, EDA, Segmentasi K-Means, Klasifikasi Channel CRISP-DM, Tentang Proyek).
- `src/data_utils.py`: Pembersihan data, perhitungan outlier IQR, transformasi `log1p`.
- `src/modeling.py`: Pipeline K-Means + PCA dan Pipeline Klasifikasi CRISP-DM bebas data leakage (`log1p` + `StandardScaler` + `OneHotEncoder(drop='first')`) untuk 6 algoritma kandidat.
- `.streamlit/config.toml`: Konfigurasi tema warna (deep teal `#0F766E` & neutral slate).
- `requirements.txt` & `.gitignore`: Dependensi Python dan pengecualian file sensitif/cache.
