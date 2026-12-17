import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_utils import CHANNEL_MAP, REGION_MAP, SPEND_COLS
from src.ui_helpers import (
    ACCENT_COLOR,
    CATEGORY_PALETTE,
    PRIMARY_COLOR,
    cached_cv_benchmark,
    get_active_data,
)

data, raw_data = get_active_data()

st.title("Wholesale Customer Analytics & Channel Prediction")
st.caption("Aplikasi Machine Learning End-to-End berbasis CRISP-DM pada UCI Wholesale Customers Dataset")

cv_df = cached_cv_benchmark(data, 42)
best_row = cv_df.iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah Pelanggan", f"{len(data):,}", f"{len(raw_data) - len(data)} baris dihapus")
c2.metric("Proporsi Horeca : Retail", f"{(data['Channel'] == 1).sum()} : {(data['Channel'] == 2).sum()}")
c3.metric("Model Terbaik (5-Fold CV)", best_row["Model"].split(" (")[0], f"F1 {best_row['F1-Score']:.2%}")
c4.metric("ROC-AUC Terbaik", f"{best_row['ROC-AUC']:.2%}", f"Acc {best_row['Accuracy']:.2%}")

st.divider()
st.markdown("#### Alur Pengerjaan (CRISP-DM)")
s1, s2, s3 = st.columns(3)
s1.info("**1. Pengantar & EDA**\nMemahami distribusi 6 kategori produk, skewness, korelasi, dan outlier pelanggan VIP.")
s2.info("**2. Preprocessing, PCA & Pemodelan**\nIsolasi *pipeline* (`log1p` + `StandardScaler` + `OneHot`), segmentasi K-Means, dan klasifikasi 6 model.")
s3.info("**3. Evaluasi & Penerapan**\nValidasi metrik, prediksi satu pelanggan dengan *preset*, serta prediksi massal CSV.")

st.divider()
left, right = st.columns([1.3, 1])
with left:
    st.markdown("#### Total Pengeluaran per Kategori Produk")
    totals = (
        data[SPEND_COLS]
        .sum()
        .sort_values(ascending=False)
        .rename_axis("Kategori")
        .reset_index(name="Total")
    )
    fig = px.bar(
        totals,
        x="Kategori",
        y="Total",
        color="Kategori",
        color_discrete_sequence=CATEGORY_PALETTE,
        text_auto=".3s",
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Total Pengeluaran (m.u.)")
    st.plotly_chart(fig, width="stretch")

with right:
    st.markdown("#### Komposisi Kanal Distribusi")
    ch = data["Channel"].map(CHANNEL_MAP).value_counts().rename_axis("Channel").reset_index(name="Jumlah")
    fig_ch = px.pie(
        ch,
        names="Channel",
        values="Jumlah",
        hole=0.55,
        color_discrete_sequence=[PRIMARY_COLOR, ACCENT_COLOR],
    )
    fig_ch.update_layout(margin=dict(t=20, b=20, l=10, r=10))
    st.plotly_chart(fig_ch, width="stretch")

tab_preview, tab_dict, tab_team = st.tabs(["Pratinjau Data", "Kamus Kolom", "Tim Penyusun"])
with tab_preview:
    preview = data.head(10).copy()
    preview["Channel"] = preview["Channel"].map(CHANNEL_MAP)
    preview["Region"] = preview["Region"].map(REGION_MAP)
    st.dataframe(preview, width="stretch")

with tab_dict:
    kamus = pd.DataFrame(
        [
            {"Kolom": "Channel", "Tipe": "Kategorikal (Target)", "Keterangan": "1 = Horeca (Hotel/Restoran/Kafe), 2 = Retail"},
            {"Kolom": "Region", "Tipe": "Nominal", "Keterangan": "1 = Lisbon, 2 = Oporto, 3 = Other Region"},
            {"Kolom": "Fresh", "Tipe": "Numerik (m.u.)", "Keterangan": "Pengeluaran tahunan produk segar"},
            {"Kolom": "Milk", "Tipe": "Numerik (m.u.)", "Keterangan": "Pengeluaran tahunan produk susu"},
            {"Kolom": "Grocery", "Tipe": "Numerik (m.u.)", "Keterangan": "Pengeluaran tahunan bahan pangan"},
            {"Kolom": "Frozen", "Tipe": "Numerik (m.u.)", "Keterangan": "Pengeluaran tahunan produk beku"},
            {"Kolom": "Detergents_Paper", "Tipe": "Numerik (m.u.)", "Keterangan": "Pengeluaran tahunan detergen & kertas"},
            {"Kolom": "Delicassen", "Tipe": "Numerik (m.u.)", "Keterangan": "Pengeluaran tahunan makanan olahan"},
        ]
    )
    st.dataframe(kamus, width="stretch", hide_index=True)

with tab_team:
    st.markdown(
        """
        **Kelas 05TPLE012 — Teknik Informatika, Universitas Pamulang**
        - **Shultonnul Arifin** (`241011402316`)
        - **Muhammad Arief Setiawan** (`241011401510`)
        """
    )
