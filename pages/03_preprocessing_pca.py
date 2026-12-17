import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.preprocessing import StandardScaler

from src.data_utils import SPEND_COLS
from src.ui_helpers import ACCENT_COLOR, PRIMARY_COLOR, cached_pca_analysis, get_active_data

data, _ = get_active_data()

st.title("Preprocessing & Reduksi Dimensi (PCA)")
st.caption("Isolasi pipeline bebas data leakage, penyetaraan skala fitur, dan analisis variansi komponen utama")

tab_pipe, tab_scale, tab_pca = st.tabs(
    ["Pipeline Bebas Leakage", "Efek Log1p & Scaling", "Reduksi Dimensi (PCA)"]
)

with tab_pipe:
    st.markdown("#### Arsitektur Pipeline Preprocessing")
    st.write(
        "Seluruh transformasi (`log1p`, `StandardScaler`, dan `OneHotEncoder`) dibungkus di dalam "
        "`Scikit-Learn Pipeline` sehingga parameter statistik hanya dihitung dari data latih di tiap fold CV."
    )
    st.code(
        """spend_pipe = Pipeline([
    ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ("scaler", StandardScaler()),
])
preprocessor = ColumnTransformer([
    ("spend", spend_pipe, SPEND_COLS),
    ("region", OneHotEncoder(drop="first", handle_unknown="ignore"), ["Region"]),
])""",
        language="python",
    )
    st.info(
        "`Region` merupakan variabel nominal (1=Lisbon, 2=Oporto, 3=Other). `OneHotEncoder(drop='first')` mencegah bias urutan angka dan multikolinearitas sempurna."
    )

with tab_scale:
    st.markdown("#### Perbandingan Skala Sebelum vs Sesudah StandardScaler (pada Log1p)")
    raw_stats = pd.DataFrame(
        {"Mean Asli": data[SPEND_COLS].mean(), "Std Asli": data[SPEND_COLS].std()}
    )
    scaled_vals = StandardScaler().fit_transform(np.log1p(data[SPEND_COLS]))
    scaled_df = pd.DataFrame(scaled_vals, columns=SPEND_COLS)
    scaled_stats = pd.DataFrame(
        {"Mean Scaled": scaled_df.mean(), "Std Scaled": scaled_df.std()}
    )
    st.dataframe(pd.concat([raw_stats, scaled_stats], axis=1).style.format("{:,.2f}"), width="stretch")

with tab_pca:
    var_df, loadings_df = cached_pca_analysis(data)
    n_comp = st.slider("Pilih jumlah komponen utama (PC)", min_value=1, max_value=len(SPEND_COLS), value=4)
    retained = float(var_df.iloc[n_comp - 1]["Kumulatif (%)"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Fitur Awal", len(SPEND_COLS))
    m2.metric("Komponen Dipilih", n_comp)
    m3.metric("Variansi Dipertahankan", f"{retained:.2f}%")

    fig_scree = px.bar(
        var_df,
        x="Komponen",
        y="Variansi (%)",
        text_auto=".1f",
        color_discrete_sequence=[PRIMARY_COLOR],
        title="Scree Plot: Proporsi Variansi per Komponen Utama",
    )
    fig_scree.add_scatter(
        x=var_df["Komponen"],
        y=var_df["Kumulatif (%)"],
        mode="lines+markers",
        name="Kumulatif (%)",
        line=dict(color=ACCENT_COLOR, width=2.5),
    )
    st.plotly_chart(fig_scree, width="stretch")

    with st.expander("Lihat Tabel Loadings (Kontribusi Fitur ke PC)"):
        st.dataframe(loadings_df.style.format("{:.3f}"), width="stretch")
