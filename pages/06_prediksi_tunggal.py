import pandas as pd
import streamlit as st

from src.data_utils import REGION_MAP, SPEND_COLS
from src.modeling import compare_models_on_sample, get_classifier_candidates
from src.ui_helpers import cached_full_classifier, get_active_data

data, _ = get_active_data()

st.title("Prediksi Satu Pelanggan")
st.caption("Simulasi klasifikasi kanal pelanggan baru (Horeca vs Retail) beserta perbandingan 6 model")

horeca_median = data[data["Channel"] == 1][SPEND_COLS].median().astype(int).to_dict()
retail_median = data[data["Channel"] == 2][SPEND_COLS].median().astype(int).to_dict()
overall_median = data[SPEND_COLS].median().astype(int).to_dict()

if "preset_values" not in st.session_state:
    st.session_state["preset_values"] = overall_median

c_mod, c_thr = st.columns([2, 1])
with c_mod:
    model_names = list(get_classifier_candidates(42).keys())
    selected_model = st.selectbox("Pilih Model Utama", model_names, index=0)
with c_thr:
    threshold = st.slider("Threshold Retail", 0.20, 0.80, 0.50, 0.05)

st.markdown("**Isi Cepat dengan Profil Contoh:**")
p1, p2, p3 = st.columns(3)
if p1.button("Contoh Horeca (Median)", width="stretch"):
    st.session_state["preset_values"] = horeca_median
if p2.button("Contoh Retail (Median)", width="stretch"):
    st.session_state["preset_values"] = retail_median
if p3.button("Median Keseluruhan", width="stretch"):
    st.session_state["preset_values"] = overall_median

preset = st.session_state["preset_values"]

with st.form("single_predict_form"):
    col1, col2, col3 = st.columns(3)
    fresh = col1.number_input("Fresh", min_value=0, value=int(preset["Fresh"]), step=500)
    milk = col2.number_input("Milk", min_value=0, value=int(preset["Milk"]), step=500)
    grocery = col3.number_input("Grocery", min_value=0, value=int(preset["Grocery"]), step=500)

    col4, col5, col6 = st.columns(3)
    frozen = col4.number_input("Frozen", min_value=0, value=int(preset["Frozen"]), step=500)
    detergents = col5.number_input("Detergents_Paper", min_value=0, value=int(preset["Detergents_Paper"]), step=500)
    delicassen = col6.number_input("Delicassen", min_value=0, value=int(preset["Delicassen"]), step=200)

    region_choice = st.selectbox(
        "Region",
        options=list(REGION_MAP.keys()),
        format_func=lambda r: f"{r} - {REGION_MAP[r]}",
    )
    submitted = st.form_submit_button("Prediksi Kanal Pelanggan", type="primary")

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
    pipe = cached_full_classifier((len(data), int(data[SPEND_COLS].sum().sum())), data, selected_model, 42)
    prob_retail = float(pipe.predict_proba(sample)[0, 1])
    prob_horeca = 1.0 - prob_retail
    pred_label = "Retail" if prob_retail >= threshold else "Horeca"

    st.success(f"Hasil Prediksi ({selected_model}): **{pred_label}**")
    r1, r2, r3 = st.columns(3)
    r1.metric("Probabilitas Horeca", f"{prob_horeca:.1%}")
    r2.metric("Probabilitas Retail", f"{prob_retail:.1%}")
    r3.metric("Threshold Aktif", f"{threshold:.2f}")

    if pred_label == "Retail":
        st.info("Rekomendasi: Tawarkan paket grosir kategori **Grocery**, **Milk**, dan **Detergents_Paper** dengan skema diskon volume.")
    else:
        st.info("Rekomendasi: Prioritaskan pasokan rutin kategori **Fresh** dan **Frozen** untuk kebutuhan operasional Hotel/Restoran/Kafe.")

    with st.expander("Bandingkan Prediksi pada Seluruh 6 Model"):
        comp_df = compare_models_on_sample(data, sample, 42, threshold)
        st.dataframe(
            comp_df.style.format({"Prob. Horeca": "{:.1%}", "Prob. Retail": "{:.1%}"}),
            width="stretch",
            hide_index=True,
        )
