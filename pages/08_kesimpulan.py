import streamlit as st

from src.ui_helpers import cached_cv_benchmark, get_active_data

data, _ = get_active_data()
cv_df = cached_cv_benchmark(data, 42)
best = cv_df.iloc[0]

st.title("Kesimpulan & Saran")
st.caption("Ringkasan temuan analisis, evaluasi model, serta rekomendasi strategis bisnis")

st.markdown("#### 1. Kesimpulan Teknis")
st.markdown(
    f"""
    - **Karakteristik Data:** Dataset Wholesale Customers (440 observasi, 0 missing value) memiliki kemencengan positif (*right-skewed*) pada fitur pengeluaran serta korelasi tinggi antara `Grocery` dan `Detergents_Paper` ($r \\approx 0.92$).
    - **Preprocessing & PCA:** Transformasi `log1p`, `StandardScaler`, dan `OneHotEncoder(drop='first')` di dalam Scikit-Learn `Pipeline` mencegah *data leakage*, sementara 4 komponen PCA sudah mempertahankan lebih dari 94% variansi data pengeluaran.
    - **Segmentasi K-Means:** Mengelompokkan pelanggan berdasarkan kesamaan profil pengeluaran untuk mendukung strategi stok dan promosi.
    - **Klasifikasi Channel:** Dari 6 algoritma kandidat pada Stratified 5-Fold CV, **{best['Model']}** meraih skor terbaik (Accuracy **{best['Accuracy']:.2%}**, F1-Score **{best['F1-Score']:.2%}**, ROC-AUC **{best['ROC-AUC']:.2%}**).
    """
)

st.markdown("#### 2. Perbandingan Ringkas 6 Model (5-Fold CV)")
st.dataframe(
    cv_df.style.format(
        {
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "ROC-AUC": "{:.2%}",
        }
    ),
    width="stretch",
    hide_index=True,
)

c1, c2 = st.columns(2)
with c1:
    st.markdown("#### 3. Saran Bisnis")
    st.info(
        """
        - **Kanal Horeca:** Fokus pada ketepatan rantai pasok dan kesegaran produk kategori `Fresh` dan `Frozen`.
        - **Kanal Retail:** Optimalkan paket grosir (*bundling*) dan diskon volume untuk kategori `Grocery`, `Milk`, dan `Detergents_Paper`.
        - **Pelanggan VIP:** Pertahankan pelanggan bernilai pembelian ekstrem dengan program loyalitas khusus.
        """
    )

with c2:
    st.markdown("#### 4. Keterbatasan & Pengembangan")
    st.warning(
        """
        - Dataset berukuran 440 baris dari tiga wilayah di Portugal (`Lisbon`, `Oporto`, `Other`), sehingga generalisasi ke wilayah lain perlu dikalibrasi ulang.
        - Model bersifat pendukung keputusan (*decision support*), bukan sistem otomatis tanpa verifikasi tim bisnis.
        """
    )
