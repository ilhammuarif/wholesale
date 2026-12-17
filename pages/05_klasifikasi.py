import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.modeling import evaluate_selected_classifier, get_classifier_candidates
from src.ui_helpers import ACCENT_COLOR, PRIMARY_COLOR, cached_cv_benchmark, get_active_data

data, _ = get_active_data()

st.title("Klasifikasi Kanal Pelanggan & Evaluasi Model")
st.caption("Perbandingan 6 model kandidat CRISP-DM untuk memprediksi Channel (Horeca vs Retail)")

with st.sidebar:
    st.subheader("Pengaturan Klasifikasi")
    model_names = list(get_classifier_candidates(42).keys())
    selected_model = st.selectbox("Model Kandidat", model_names, index=0)
    test_ratio = st.slider("Rasio Data Uji", min_value=0.15, max_value=0.35, value=0.20, step=0.05)
    threshold = st.slider("Threshold Probabilitas Retail", min_value=0.20, max_value=0.80, value=0.50, step=0.05)
    clf_seed = int(st.number_input("Random State", min_value=0, max_value=9999, value=42, key="clf_seed"))

tab_bench, tab_detail = st.tabs(["Benchmark 6 Model (5-Fold CV)", f"Evaluasi Detail: {selected_model}"])

with tab_bench:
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
        hide_index=True,
    )

    fig_bench = px.bar(
        cv_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "F1-Score", "ROC-AUC"],
            var_name="Metrik",
            value_name="Skor",
        ),
        x="Model",
        y="Skor",
        color="Metrik",
        barmode="group",
        color_discrete_sequence=[PRIMARY_COLOR, ACCENT_COLOR, "#0369A1"],
        title="Perbandingan Performa 6 Model (Stratified 5-Fold CV)",
    )
    fig_bench.update_yaxes(range=[0.75, 1.0], tickformat=".0%")
    st.plotly_chart(fig_bench, width="stretch")

with tab_detail:
    eval_res = evaluate_selected_classifier(data, selected_model, test_ratio, clf_seed, threshold=threshold)
    m = eval_res["metrics"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{m['accuracy']:.2%}")
    k2.metric("Precision", f"{m['precision']:.2%}")
    k3.metric("Recall", f"{m['recall']:.2%}")
    k4.metric("F1-Score", f"{m['f1']:.2%}")
    k5.metric("ROC-AUC", f"{m['roc_auc']:.2%}")
    st.caption(
        f"Stratified Split: {eval_res['n_train']} data latih, {eval_res['n_test']} data uji | Threshold: {threshold:.2f}."
    )

    c_cm, c_roc = st.columns(2)
    with c_cm:
        fig_cm = px.imshow(
            eval_res["cm"],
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
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"ROC (AUC = {m['roc_auc']:.3f})",
                line=dict(color=PRIMARY_COLOR, width=2.5),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(color="#94A3B8", dash="dash"),
            )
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
