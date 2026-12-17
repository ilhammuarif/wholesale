import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score

from src.data_utils import CHANNEL_MAP, SPEND_COLS
from src.modeling import get_classifier_candidates
from src.ui_helpers import cached_full_classifier, get_active_data

data, _ = get_active_data()

st.title("Prediksi Massal (CSV)")
st.caption("Unggah file CSV berisi banyak pelanggan untuk memprediksi Channel secara batch")

REQUIRED_INPUT_COLS = ["Region"] + SPEND_COLS

with st.expander("Format Kolom CSV & Template"):
    st.write("Kolom wajib: `Region`, `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`.")
    st.write("Kolom opsional: `Channel` (1=Horeca, 2=Retail). Jika disertakan, aplikasi otomatis menghitung akurasi prediksi.")
    sample_template = data[REQUIRED_INPUT_COLS].head(10)
    st.download_button(
        "Unduh Contoh Template CSV (10 baris)",
        sample_template.to_csv(index=False).encode("utf-8"),
        "template_wholesale_batch.csv",
        "text/csv",
    )

c1, c2 = st.columns([2, 1])
with c1:
    selected_model = st.selectbox("Model Klasifikasi", list(get_classifier_candidates(42).keys()), index=0)
with c2:
    threshold = st.slider("Threshold Retail", 0.20, 0.80, 0.50, 0.05)

batch_file = st.file_uploader("Unggah CSV untuk prediksi massal", type=["csv"], key="batch_csv")
use_sample = st.checkbox("Tidak punya file? Gunakan 20 baris contoh dari dataset aktif")

batch_df = None
if batch_file is not None:
    try:
        batch_df = pd.read_csv(batch_file)
    except Exception as exc:
        st.error(f"Gagal membaca CSV: {exc}")
elif use_sample:
    batch_df = data.sample(min(20, len(data)), random_state=42).reset_index(drop=True)

if batch_df is not None:
    missing = [c for c in REQUIRED_INPUT_COLS if c not in batch_df.columns]
    if missing:
        st.error("Kolom CSV belum lengkap: " + ", ".join(missing))
    else:
        clean_batch = batch_df.copy()
        for col in REQUIRED_INPUT_COLS:
            clean_batch[col] = pd.to_numeric(clean_batch[col], errors="coerce")
        clean_batch = clean_batch.dropna(subset=REQUIRED_INPUT_COLS)

        if clean_batch.empty:
            st.warning("Tidak ada baris valid untuk diprediksi.")
        else:
            pipe = cached_full_classifier((len(data), int(data[SPEND_COLS].sum().sum())), data, selected_model, 42)
            probs = pipe.predict_proba(clean_batch[SPEND_COLS + ["Region"]])[:, 1]
            preds = (probs >= threshold).astype(int)

            out_df = clean_batch.copy()
            out_df["Prediksi_Channel"] = ["Retail" if p == 1 else "Horeca" for p in preds]
            out_df["Prob_Retail"] = probs

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Baris Diprediksi", len(out_df))
            m2.metric("Prediksi Horeca", int((preds == 0).sum()))
            m3.metric("Prediksi Retail", int((preds == 1).sum()))

            if "Channel" in out_df.columns and out_df["Channel"].isin([1, 2]).all():
                y_true = (out_df["Channel"] == 2).astype(int)
                st.success(
                    f"Evaluasi terhadap kolom Channel aktual — Accuracy: **{accuracy_score(y_true, preds):.2%}**, "
                    f"F1-Score: **{f1_score(y_true, preds, zero_division=0):.2%}**"
                )
                out_df["Aktual_Channel"] = out_df["Channel"].map(CHANNEL_MAP)

            st.dataframe(out_df.style.format({"Prob_Retail": "{:.2%}"}), width="stretch")
            st.download_button(
                "Unduh Hasil Prediksi Massal (CSV)",
                out_df.to_csv(index=False).encode("utf-8"),
                "hasil_prediksi_massal_wholesale.csv",
                "text/csv",
            )
