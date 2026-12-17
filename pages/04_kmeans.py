import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_utils import CHANNEL_MAP, REGION_MAP, SPEND_COLS
from src.modeling import compute_k_sweep, fit_clustering
from src.ui_helpers import CATEGORY_PALETTE, PRIMARY_COLOR, get_active_data

data, _ = get_active_data()

st.title("Segmentasi Pelanggan (K-Means Clustering)")
st.caption("Pengelompokan pelanggan berdasarkan 6 fitur pengeluaran terstandardisasi")

with st.sidebar:
    st.subheader("Pengaturan K-Means")
    k = st.slider("Jumlah cluster (K)", min_value=2, max_value=8, value=4)
    seed = int(st.number_input("Random state", min_value=0, max_value=9999, value=42))

_, _, labels, metrics, coords, pca_var = fit_clustering(data, SPEND_COLS, k, seed)

m1, m2, m3 = st.columns(3)
m1.metric("Silhouette Score", f"{metrics['silhouette']:.3f}", help="Mendekati 1 semakin baik.")
m2.metric("Davies-Bouldin Index", f"{metrics['dbi']:.3f}", help="Semakin rendah semakin baik.")
m3.metric("Calinski-Harabasz Score", f"{metrics['chs']:,.1f}", help="Semakin tinggi semakin baik.")

result = data.copy()
result["Cluster"] = labels

left, right = st.columns([1, 1.4])
with left:
    st.markdown("#### Ukuran Cluster")
    counts = (
        result["Cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Jumlah Pelanggan")
    )
    counts["Cluster"] = counts["Cluster"].astype(str)
    fig_bar = px.bar(
        counts,
        x="Cluster",
        y="Jumlah Pelanggan",
        color="Cluster",
        color_discrete_sequence=CATEGORY_PALETTE,
        text="Jumlah Pelanggan",
    )
    fig_bar.update_layout(showlegend=False)
    st.plotly_chart(fig_bar, width="stretch")

with right:
    st.markdown("#### Proyeksi Cluster (PCA 2D)")
    plot_df = pd.DataFrame(
        {"PC1": coords[:, 0], "PC2": coords[:, 1], "Cluster": labels.astype(str)}
    )
    fig_pca = px.scatter(
        plot_df,
        x="PC1",
        y="PC2",
        color="Cluster",
        color_discrete_sequence=CATEGORY_PALETTE,
        title=f"PCA 2D ({pca_var:.1f}% variansi dijelaskan)",
    )
    st.plotly_chart(fig_pca, width="stretch")

st.markdown("#### Profil Rata-rata Pengeluaran per Cluster")
profiles = result.groupby("Cluster")[SPEND_COLS].mean()
st.dataframe(profiles.style.format("{:,.1f}"), width="stretch")

chosen = st.selectbox("Analisis detail & rekomendasi untuk Cluster", sorted(result["Cluster"].unique()))
p = profiles.loc[chosen].sort_values(ascending=False)
top_cat, low_cat = p.index[0], p.index[-1]

c_prof, c_meta = st.columns([1.4, 1])
with c_prof:
    fig_prof = px.bar(
        x=p.index,
        y=p.values,
        color_discrete_sequence=[PRIMARY_COLOR],
        labels={"x": "Kategori Produk", "y": "Rata-rata Pengeluaran"},
        title=f"Karakteristik Cluster {chosen}",
    )
    st.plotly_chart(fig_prof, width="stretch")
with c_meta:
    st.markdown(f"**Interpretasi Cluster {chosen}**")
    st.write(
        f"Pengeluaran tertinggi berada pada **{top_cat}** dan terendah pada **{low_cat}**. "
        f"Strategi yang disarankan adalah menjaga ketersediaan stok **{top_cat}** serta menawarkan paket bundling untuk **{low_cat}**."
    )
    ch_prof = result[result["Cluster"] == chosen]["Channel"].map(CHANNEL_MAP).value_counts().rename("Jumlah")
    reg_prof = result[result["Cluster"] == chosen]["Region"].map(REGION_MAP).value_counts().rename("Jumlah")
    st.dataframe(ch_prof.to_frame(), width="stretch")
    st.dataframe(reg_prof.to_frame(), width="stretch")

st.markdown("#### Evaluasi Pemilihan Jumlah Cluster (K = 2 s.d. 8)")
scores_df = compute_k_sweep(data, SPEND_COLS, seed)
e1, e2 = st.columns(2)
with e1:
    st.plotly_chart(
        px.line(scores_df, x="K", y="Inertia", markers=True, title="Kurva Elbow (Inertia)"),
        width="stretch",
    )
with e2:
    st.plotly_chart(
        px.line(scores_df, x="K", y="Silhouette", markers=True, title="Silhouette Score per K"),
        width="stretch",
    )

st.download_button(
    "Unduh Hasil Segmentasi (CSV)",
    result.to_csv(index=False).encode("utf-8"),
    "hasil_segmentasi_wholesale.csv",
    "text/csv",
)
