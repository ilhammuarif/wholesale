import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from src.data_utils import SPEND_COLS


def fit_clustering(data: pd.DataFrame, features: list[str], k: int, seed: int):
    """Melatih K-Means pada fitur terstandardisasi dan mengembalikan metrik serta koordinat PCA."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(data[features])
    model = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = model.fit_predict(x_scaled)

    metrics = {
        "silhouette": silhouette_score(x_scaled, labels),
        "dbi": davies_bouldin_score(x_scaled, labels),
        "chs": calinski_harabasz_score(x_scaled, labels),
    }

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(x_scaled)
    pca_var = float(pca.explained_variance_ratio_.sum() * 100)

    return model, x_scaled, labels, metrics, coords, pca_var


def compute_k_sweep(data: pd.DataFrame, features: list[str], seed: int, k_range=range(2, 9)) -> pd.DataFrame:
    """Menghitung inertia dan silhouette score untuk rentang nilai K."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(data[features])
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(x_scaled)
        rows.append(
            {
                "K": k,
                "Inertia": km.inertia_,
                "Silhouette": silhouette_score(x_scaled, labels),
            }
        )
    return pd.DataFrame(rows)


def _build_preprocessor() -> ColumnTransformer:
    """Pipeline preprocessing bebas data leakage: log1p + StandardScaler untuk pengeluaran, OneHot untuk Region."""
    spend_pipe = Pipeline(
        [
            ("log1p", FunctionTransformer(np.log1p, validate=False, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    region_pipe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("spend", spend_pipe, SPEND_COLS),
            ("region", region_pipe, ["Region"]),
        ]
    )


def get_classifier_candidates(seed: int) -> dict:
    """Mengembalikan 6 kandidat model klasifikasi sesuai alur CRISP-DM."""
    return {
        "Random Forest (Tuned)": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_split=5, random_state=seed
        ),
        "SVC (RBF Kernel)": CalibratedClassifierCV(
            SVC(C=1.5, kernel="rbf", random_state=seed), cv=3
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, max_depth=5, random_state=seed),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=7),
        "Logistic Regression (L2)": LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
        "Gaussian Naive Bayes": GaussianNB(),
    }


def build_classification_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", _build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def run_cv_benchmark(data: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Menjalankan Stratified 5-Fold CV untuk membandingkan 6 model kandidat pada target Channel."""
    x = data[SPEND_COLS + ["Region"]]
    # Target biner: 0 = Horeca (Channel 1), 1 = Retail (Channel 2)
    y = (data["Channel"] == 2).astype(int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows = []
    for name, est in get_classifier_candidates(seed).items():
        pipe = build_classification_pipeline(est)
        res = cross_validate(pipe, x, y, cv=cv, scoring=scoring, n_jobs=1)
        rows.append(
            {
                "Model": name,
                "Accuracy": float(res["test_accuracy"].mean()),
                "Precision": float(res["test_precision"].mean()),
                "Recall": float(res["test_recall"].mean()),
                "F1-Score": float(res["test_f1"].mean()),
                "ROC-AUC": float(res["test_roc_auc"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)


def evaluate_selected_classifier(
    data: pd.DataFrame, model_name: str, test_size: float, seed: int, threshold: float = 0.50
) -> dict:
    """Melatih dan mengevaluasi satu model terpilih pada stratified train-test split."""
    x = data[SPEND_COLS + ["Region"]]
    y = (data["Channel"] == 2).astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=seed
    )

    estimator = get_classifier_candidates(seed)[model_name]
    pipe = build_classification_pipeline(estimator)
    pipe.fit(x_train, y_train)

    y_prob = pipe.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    feature_names = pipe.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [n.split("__")[-1] for n in feature_names]
    clf = pipe.named_steps["classifier"]

    importance_df = None
    if hasattr(clf, "feature_importances_"):
        importance_df = pd.DataFrame(
            {"Fitur": clean_names, "Skor": clf.feature_importances_}
        ).sort_values("Skor", ascending=True)
    elif hasattr(clf, "coef_"):
        importance_df = pd.DataFrame(
            {"Fitur": clean_names, "Skor": np.abs(clf.coef_[0])}
        ).sort_values("Skor", ascending=True)

    return {
        "pipeline": pipe,
        "metrics": {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
        },
        "cm": cm,
        "roc": (fpr, tpr),
        "importance": importance_df,
        "n_train": len(x_train),
        "n_test": len(x_test),
    }


def compute_pca_analysis(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menghitung variansi yang dijelaskan PCA pada fitur pengeluaran (log1p + StandardScaler)."""
    x_log = np.log1p(data[SPEND_COLS])
    x_scaled = StandardScaler().fit_transform(x_log)
    pca = PCA(n_components=len(SPEND_COLS))
    pca.fit(x_scaled)

    var_df = pd.DataFrame(
        {
            "Komponen": [f"PC{i}" for i in range(1, len(SPEND_COLS) + 1)],
            "Variansi (%)": pca.explained_variance_ratio_ * 100,
            "Kumulatif (%)": np.cumsum(pca.explained_variance_ratio_) * 100,
        }
    )
    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=SPEND_COLS,
        columns=[f"PC{i}" for i in range(1, len(SPEND_COLS) + 1)],
    )
    return var_df, loadings_df


def train_full_classifier(data: pd.DataFrame, model_name: str, seed: int) -> Pipeline:
    """Melatih model pada seluruh data bersih untuk inferensi pelanggan baru atau batch CSV."""
    x = data[SPEND_COLS + ["Region"]]
    y = (data["Channel"] == 2).astype(int)
    pipe = build_classification_pipeline(get_classifier_candidates(seed)[model_name])
    pipe.fit(x, y)
    return pipe


def compare_models_on_sample(data: pd.DataFrame, sample: pd.DataFrame, seed: int, threshold: float) -> pd.DataFrame:
    """Membandingkan probabilitas prediksi dari seluruh 6 model kandidat untuk satu pelanggan."""
    x = data[SPEND_COLS + ["Region"]]
    y = (data["Channel"] == 2).astype(int)
    rows = []
    for name, est in get_classifier_candidates(seed).items():
        pipe = build_classification_pipeline(est)
        pipe.fit(x, y)
        prob_retail = float(pipe.predict_proba(sample)[0, 1])
        pred_label = "Retail" if prob_retail >= threshold else "Horeca"
        rows.append(
            {
                "Model": name,
                "Prob. Horeca": 1.0 - prob_retail,
                "Prob. Retail": prob_retail,
                "Keputusan": pred_label,
            }
        )
    return pd.DataFrame(rows)
