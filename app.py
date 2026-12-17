import pandas as pd
import streamlit as st

from src.data_utils import ALL_COLS, prepare_data

st.set_page_config(
    page_title="Wholesale Customer Analytics",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_default_data() -> pd.DataFrame:
    return pd.read_csv("data/Wholesale_customers.csv")


with st.sidebar:
    st.subheader("Sumber Dataset")
    uploaded = st.file_uploader("Unggah CSV (opsional)", type=["csv"])
    st.caption(
        "Kolom wajib: Channel, Region, Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen."
    )

try:
    source = pd.read_csv(uploaded) if uploaded is not None else load_default_data()
    missing_cols = [c for c in ALL_COLS if c not in source.columns]
    if missing_cols:
        st.error("Kolom dataset tidak lengkap: " + ", ".join(missing_cols))
        st.stop()
    raw_data = source[ALL_COLS].copy()
    active_data = prepare_data(raw_data)
except Exception as exc:
    st.error(f"Gagal membaca dataset: {exc}")
    st.stop()

if active_data.empty:
    st.error("Tidak ada baris data valid setelah pemeriksaan data.")
    st.stop()

st.session_state["raw_data"] = raw_data
st.session_state["active_data"] = active_data

pg = st.navigation(
    {
        "Pengantar": [
            st.Page("pages/01_beranda.py", title="Beranda", icon="🏠", default=True),
            st.Page("pages/02_eda.py", title="Exploratory Data Analysis", icon="🔍"),
        ],
        "Pengolahan & Model": [
            st.Page("pages/03_preprocessing_pca.py", title="Preprocessing & PCA", icon="⚙️"),
            st.Page("pages/04_kmeans.py", title="Segmentasi K-Means", icon="🧩"),
            st.Page("pages/05_klasifikasi.py", title="Klasifikasi & Evaluasi", icon="📈"),
        ],
        "Penerapan": [
            st.Page("pages/06_prediksi_tunggal.py", title="Prediksi Satu Pelanggan", icon="🎯"),
            st.Page("pages/07_prediksi_massal.py", title="Prediksi Massal (CSV)", icon="📂"),
            st.Page("pages/08_kesimpulan.py", title="Kesimpulan & Saran", icon="📝"),
        ],
    }
)

with st.sidebar:
    st.divider()
    st.caption("**Tim Penyusun (05TPLE012)**")
    st.caption("• Shultonnul Arifin (241011402316)")
    st.caption("• Muhammad Arief Setiawan (241011401510)")

pg.run()
