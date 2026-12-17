import pandas as pd
import streamlit as st

from src.modeling import compute_pca_analysis, run_cv_benchmark, train_full_classifier

PRIMARY_COLOR = "#0F766E"
ACCENT_COLOR = "#D97706"
CATEGORY_PALETTE = ["#0F766E", "#14B8A6", "#0369A1", "#D97706", "#64748B", "#334155"]


def get_active_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mengambil dataset aktif dan raw dataset dari session_state."""
    return st.session_state["active_data"], st.session_state["raw_data"]


@st.cache_data
def cached_cv_benchmark(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    return run_cv_benchmark(df, seed)


@st.cache_data
def cached_pca_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return compute_pca_analysis(df)


@st.cache_resource
def cached_full_classifier(df_hash_key: tuple, _df: pd.DataFrame, model_name: str, seed: int):
    return train_full_classifier(_df, model_name, seed)
