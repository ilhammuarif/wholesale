import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_utils import (
    ALL_COLS,
    CHANNEL_MAP,
    REGION_MAP,
    SPEND_COLS,
    apply_log1p,
    compute_iqr_outliers,
    prepare_data,
)
from src.modeling import (
    compute_k_sweep,
    evaluate_selected_classifier,
    fit_clustering,
    get_classifier_candidates,
    run_cv_benchmark,
)

st.set_page_config(
    page_title="Wholesale Customer Analytics",
    page_icon="📊",
    layout="wide",
)

PRIMARY_COLOR = "#0F766E"
ACCENT_COLOR = "#D97706"
CATEGORY_PALETTE = ["#0F766E", "#14B8A6", "#0369A1", "#D97706", "#64748B", "#334155"]


@st.cache_data
def load_default_data() -> pd.DataFrame:
    return pd.read_csv("data/Wholesale_customers.csv")


@st.cache_data
def cached_cv_benchmark(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    return run_cv_benchmark(df, seed)


st.title("Wholesale Customer Analytics & Channel Prediction")
st.caption(
    "Eksplorasi Data (EDA), Segmentasi K-Means, dan Klasifikasi Kanal Pelanggan Grosir berbasis CRISP-DM"
)

with st.sidebar:
    st.header("Navigasi")
    page = st.radio(
        "Pilih Halaman",
        [
            "Dashboard",
            "Exploratory Data Analysis",
            "Segmentasi K-Means",
            "Klasifikasi Channel (CRISP-DM)",
            "Tentang Proyek",
        ],
    )
    st.divider()
    st.subheader("Sumber Dataset")
    uploaded = st.file_uploader("Unggah CSV (opsional)", type=["csv"])
    st.caption(
        "Kolom wajib: Channel, Region, Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen."
    )
    st.divider()
    st.caption("**Tim Penyusun (05TPLE012)**")
    st.caption("• Shultonnul Arifin (241011402316)")
    st.caption("• Muhammad Arief Setiawan (241011401510)")

try:
    source = pd.read_csv(uploaded) if uploaded is not None else load_default_data()
    missing_cols = [c for c in ALL_COLS if c not in source.columns]
    if missing_cols:
        st.error("Kolom dataset tidak lengkap: " + ", ".join(missing_cols))
        st.stop()
    raw_data = source[ALL_COLS].copy()
    data = prepare_data(raw_data)
except Exception as exc:
    st.error(f"Gagal membaca dataset: {exc}")
    st.stop()

if data.empty:
    st.error("Tidak ada baris data valid setelah pemeriksaan data.")
    st.stop()

if page == "Dashboard":
    st.subheader("Ringkasan Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Pelanggan", f"{len(data):,}")
    c2.metric("Fitur Pengeluaran", len(SPEND_COLS))
    c3.metric("Missing Value Awal", f"{int(raw_data.isna().sum().sum()):,}")
    c4.metric("Baris Tidak Valid Dihapus", f"{len(raw_data) - len(data):,}")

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
        st.markdown("#### Komposisi Kanal & Wilayah")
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

    st.markdown("#### Pratinjau Data")
    preview = data.head(10).copy()
    preview["Channel"] = preview["Channel"].map(CHANNEL_MAP)
    preview["Region"] = preview["Region"].map(REGION_MAP)
    st.dataframe(preview, width="stretch")

elif page == "Exploratory Data Analysis":
    st.subheader("Exploratory Data Analysis (EDA)")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Statistik Deskriptif", "Distribusi & Log1p", "Korelasi", "Outlier (IQR)"]
    )

    with tab1:
        st.markdown("#### Ringkasan Statistik Fitur Pengeluaran")
        st.dataframe(data[SPEND_COLS].describe().T.style.format("{:,.2f}"), width="stretch")
        st.caption(
            "Perbedaan skala yang besar antara Fresh (median tinggi) dan Delicassen menuntut standardisasi sebelum pemodelan."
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

elif page == "Segmentasi K-Means":
    st.subheader("Segmentasi Pelanggan (K-Means Clustering)")
    st.write(
        "Model mengelompokkan pelanggan berdasarkan 6 fitur pengeluaran yang telah distandardisasi. "
        "Channel dan Region hanya dipakai untuk memaknai profil cluster."
    )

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

elif page == "Klasifikasi Channel (CRISP-DM)":
    st.subheader("Klasifikasi Kanal Pelanggan: Horeca vs Retail")
    st.write(
        "Memprediksi `Channel` (Horeca vs Retail) menggunakan pipeline preprocessing bebas data leakage "
        "(`log1p` + `StandardScaler` pada fitur pengeluaran dan `OneHotEncoder(drop='first')` pada `Region`)."
    )

    with st.sidebar:
        st.subheader("Pengaturan Klasifikasi")
        model_names = list(get_classifier_candidates(42).keys())
        selected_model = st.selectbox("Pilih Model Kandidat", model_names, index=0)
        test_ratio = st.slider("Rasio Data Uji (Test Size)", min_value=0.15, max_value=0.35, value=0.20, step=0.05)
        clf_seed = int(st.number_input("Random State", min_value=0, max_value=9999, value=42, key="clf_seed"))

    st.markdown("#### 1. Benchmark 6 Model Kandidat (Stratified 5-Fold Cross-Validation)")
    cv_df = cached_cv_benchmark(data, clf_seed)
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
    )

    fig_bench = px.bar(
        cv_df.melt(id_vars="Model", value_vars=["Accuracy", "F1-Score", "ROC-AUC"], var_name="Metrik", value_name="Skor"),
        x="Model",
        y="Skor",
        color="Metrik",
        barmode="group",
        color_discrete_sequence=[PRIMARY_COLOR, ACCENT_COLOR, "#0369A1"],
        title="Perbandingan Performa 6 Model (5-Fold CV)",
    )
    fig_bench.update_yaxes(range=[0.75, 1.0], tickformat=".0%")
    st.plotly_chart(fig_bench, width="stretch")

    st.divider()
    st.markdown(f"#### 2. Evaluasi Detail pada Data Uji: {selected_model}")
    eval_res = evaluate_selected_classifier(data, selected_model, test_ratio, clf_seed)
    m = eval_res["metrics"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{m['accuracy']:.2%}")
    k2.metric("Precision", f"{m['precision']:.2%}")
    k3.metric("Recall", f"{m['recall']:.2%}")
    k4.metric("F1-Score", f"{m['f1']:.2%}")
    k5.metric("ROC-AUC", f"{m['roc_auc']:.2%}")
    st.caption(f"Pembagian Stratified Split: {eval_res['n_train']} data latih, {eval_res['n_test']} data uji.")

    c_cm, c_roc = st.columns(2)
    with c_cm:
        cm = eval_res["cm"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Prediksi: Horeca", "Prediksi: Retail"],
            y=["Aktual: Horeca", "Aktual: Retail"],
            color_continuous_scale="Teal",
            title="Confusion Matrix",
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_cm, width="stretch")

    with c_roc:
        fpr, tpr = eval_res["roc"]
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {m['roc_auc']:.3f})", line=dict(color=PRIMARY_COLOR, width=2.5))
        )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(color="#94A3B8", dash="dash"))
        )
        fig_roc.update_layout(
            title="Kurva ROC",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
        )
        st.plotly_chart(fig_roc, width="stretch")

    if eval_res["importance"] is not None:
        st.markdown("#### Faktor Penentu Prediksi (Feature Importance)")
        fig_imp = px.bar(
            eval_res["importance"],
            x="Skor",
            y="Fitur",
            orientation="h",
            color_discrete_sequence=[PRIMARY_COLOR],
        )
        st.plotly_chart(fig_imp, width="stretch")

    st.divider()
    st.markdown("#### 3. Simulasi Prediksi Pelanggan Baru")
    with st.form("predict_form"):
        p_col1, p_col2, p_col3 = st.columns(3)
        fresh = p_col1.number_input("Fresh", min_value=0, value=int(data["Fresh"].median()), step=500)
        milk = p_col2.number_input("Milk", min_value=0, value=int(data["Milk"].median()), step=500)
        grocery = p_col3.number_input("Grocery", min_value=0, value=int(data["Grocery"].median()), step=500)

        p_col4, p_col5, p_col6 = st.columns(3)
        frozen = p_col4.number_input("Frozen", min_value=0, value=int(data["Frozen"].median()), step=500)
        detergents = p_col5.number_input(
            "Detergents_Paper", min_value=0, value=int(data["Detergents_Paper"].median()), step=500
        )
        delicassen = p_col6.number_input(
            "Delicassen", min_value=0, value=int(data["Delicassen"].median()), step=200
        )

        region_choice = st.selectbox(
            "Region",
            options=list(REGION_MAP.keys()),
            format_func=lambda r: f"{r} - {REGION_MAP[r]}",
        )
        submitted = st.form_submit_button("Prediksi Kanal Pelanggan")

    if submitted:
        sample = pd.DataFrame(
            [
                {
                    "Fresh": fresh,
                    "Milk": milk,
                    "Grocery": grocery,
                    "Frozen": frozen,
                    "Detergents_Paper": detergents,
                    "Delicassen": delicassen,
                    "Region": region_choice,
                }
            ]
        )
        pipe = eval_res["pipeline"]
        pred_cls = int(pipe.predict(sample)[0])
        probs = pipe.predict_proba(sample)[0]
        pred_label = "Retail" if pred_cls == 1 else "Horeca"
        confidence = float(probs[pred_cls])

        st.success(f"Hasil Prediksi ({selected_model}): **{pred_label}** (Keyakinan: {confidence:.1%})")
        st.caption(f"Probabilitas Horeca: {probs[0]:.1%} | Probabilitas Retail: {probs[1]:.1%}")

else:
    st.subheader("Tentang Proyek & Tim Penyusun")
    st.markdown(
        """
        **Judul Proyek:** Analisis, Segmentasi, dan Klasifikasi Pelanggan Wholesale Menggunakan CRISP-DM.

        **Tim Penyusun (Kelas 05TPLE012 — Teknik Informatika UNPAM):**
        - **Shultonnul Arifin** (`241011402316`)
        - **Muhammad Arief Setiawan** (`241011401510`)

        **Dataset:** UCI Wholesale Customers Dataset (440 observasi, 8 atribut: `Channel`, `Region`, `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`).

        **Alur Kerja CRISP-DM:**
        1. **Business Understanding:** Memahami segmen pembelian dan memprediksi kanal distribusi pelanggan (`Horeca` vs `Retail`).
        2. **Data Understanding (EDA):** Statistik deskriptif, deteksi skewness (`log1p`), korelasi multikolinearitas, dan outlier IQR.
        3. **Data Preparation:** Isolasi data latih/uji menggunakan Scikit-Learn `Pipeline` (`log1p` + `StandardScaler` + `OneHotEncoder`) untuk mencegah *data leakage*.
        4. **Modeling:** Segmentasi tak terawasi dengan **K-Means** serta klasifikasi terawasi dengan 6 kandidat model (**Random Forest**, **SVC RBF**, **HistGradientBoosting**, **KNN**, **Logistic Regression**, **Gaussian Naive Bayes**).
        5. **Evaluation:** Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score (clustering); serta Accuracy, Precision, Recall, F1-Score, ROC-AUC, dan Confusion Matrix (klasifikasi).
        6. **Deployment:** Aplikasi web interaktif menggunakan Streamlit dan di-hosting melalui Streamlit Community Cloud.
        """
    )
