import plotly.express as px
import streamlit as st

from src.data_utils import SPEND_COLS, apply_log1p, compute_iqr_outliers
from src.ui_helpers import PRIMARY_COLOR, get_active_data

data, raw_data = get_active_data()

st.title("Exploratory Data Analysis (EDA)")
st.caption("Audit kualitas data, statistik deskriptif, transformasi skewness, korelasi, dan deteksi outlier IQR")

q1, q2, q3, q4 = st.columns(4)
q1.metric("Baris Valid", f"{len(data):,}")
q2.metric("Missing Value", f"{int(raw_data.isna().sum().sum()):,}")
q3.metric("Duplikat", f"{int(data.duplicated().sum()):,}")
q4.metric("Fitur Pengeluaran", len(SPEND_COLS))

tab1, tab2, tab3, tab4 = st.tabs(
    ["Statistik Deskriptif", "Distribusi & Log1p", "Korelasi", "Outlier (IQR)"]
)

with tab1:
    st.markdown("#### Ringkasan Statistik Fitur Pengeluaran")
    st.dataframe(data[SPEND_COLS].describe().T.style.format("{:,.2f}"), width="stretch")
    st.caption(
        "Perbedaan skala yang besar antara Fresh dan Delicassen menuntut standardisasi sebelum pemodelan."
    )

with tab2:
    col_a, col_b = st.columns([2, 1])
    with col_a:
        selected = st.selectbox("Pilih kategori produk", SPEND_COLS)
    with col_b:
        use_log = st.toggle("Terapkan Transformasi Log1p", value=False)

    series = apply_log1p(data[selected]) if use_log else data[selected]
    skew_val = float(series.skew())
    label = f"log1p({selected})" if use_log else selected

    fig = px.histogram(
        x=series,
        nbins=35,
        marginal="box",
        color_discrete_sequence=[PRIMARY_COLOR],
        labels={"x": label},
        title=f"Distribusi {label} (Skewness: {skew_val:.2f})",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Transformasi log1p mereduksi kemencengan positif (right-skewed) sehingga sebaran lebih stabil untuk pemodelan."
    )

with tab3:
    corr = data[SPEND_COLS].corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="Tealrose",
        zmin=-1,
        zmax=1,
        title="Matriks Korelasi Pearson Fitur Pengeluaran",
    )
    st.plotly_chart(fig, width="stretch")
    st.info(
        "Grocery dan Detergents_Paper memiliki korelasi linear tinggi (~0.92). Pada pemodelan linear, multikolinearitas ini perlu diperhatikan."
    )

with tab4:
    st.markdown("#### Deteksi Outlier dengan Metode IQR")
    outlier_df = compute_iqr_outliers(data)
    st.dataframe(
        outlier_df.style.format({"Batas Bawah": "{:,.1f}", "Batas Atas": "{:,.1f}", "Jumlah Outlier": "{:,}"}),
        width="stretch",
    )
    col_box = st.selectbox("Pilih fitur untuk Boxplot", SPEND_COLS, key="boxcol")
    fig = px.box(
        data,
        y=col_box,
        points="outliers",
        color_discrete_sequence=[PRIMARY_COLOR],
        title=f"Boxplot {col_box}",
    )
    st.plotly_chart(fig, width="stretch")
    st.warning(
        "Outlier tidak otomatis dihapus karena nilai pembelian tinggi merepresentasikan pelanggan VIP berskala besar."
    )
