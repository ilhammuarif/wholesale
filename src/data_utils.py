import numpy as np
import pandas as pd

SPEND_COLS = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
ALL_COLS = ["Channel", "Region"] + SPEND_COLS
CHANNEL_MAP = {1: "Horeca", 2: "Retail"}
REGION_MAP = {1: "Lisbon", 2: "Oporto", 3: "Other Region"}


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan nilai non-numerik dan pengeluaran negatif."""
    clean = data.copy()
    for col in ALL_COLS:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean = clean.dropna(subset=ALL_COLS)
    clean = clean[(clean[SPEND_COLS] >= 0).all(axis=1)]
    clean["Channel"] = clean["Channel"].astype(int)
    clean["Region"] = clean["Region"].astype(int)
    return clean


def compute_iqr_outliers(data: pd.DataFrame) -> pd.DataFrame:
    """Menghitung batas bawah/atas dan jumlah outlier IQR per fitur pengeluaran."""
    rows = []
    for col in SPEND_COLS:
        q1, q3 = data[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((data[col] < low) | (data[col] > high)).sum())
        rows.append(
            {
                "Fitur": col,
                "Batas Bawah": low,
                "Batas Atas": high,
                "Jumlah Outlier": count,
            }
        )
    return pd.DataFrame(rows).set_index("Fitur")


def apply_log1p(series: pd.Series) -> pd.Series:
    """Transformasi log1p untuk mereduksi skewness positif pada data pengeluaran."""
    return np.log1p(series)
