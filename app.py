"""Aplikasi Streamlit untuk prediksi Customer Churn."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "churn_model_artifact.joblib"

st.set_page_config(page_title="Prediksi Customer Churn", page_icon="📊", layout="wide")


@st.cache_resource
def load_artifact(path):
    return joblib.load(path)


def parse_artifact(artifact):
    """Ambil model, scaler, encoder, dan daftar fitur dari artifact."""
    if not isinstance(artifact, dict):
        return artifact, None, {}, getattr(artifact, "feature_names_in_", None)

    model = None
    for key in ("model", "pipeline", "classifier", "best_model"):
        if key in artifact:
            model = artifact[key]
            break
    if model is None:
        raise ValueError(f"Model tidak ditemukan. Key yang tersedia: {list(artifact)}")

    scaler = artifact.get("scaler")
    encoders = artifact.get("encoders") or artifact.get("label_encoders") or {}
    if not isinstance(encoders, dict):
        raise ValueError("Format encoder tidak didukung (harus dictionary per kolom).")

    features = getattr(model, "feature_names_in_", None)
    if features is None:
        for key in ("feature_names_in_", "feature_names", "features", "columns"):
            if key in artifact:
                features = artifact[key]
                break
    return model, scaler, encoders, features


def pipeline_categories(model):
    """Ambil pilihan kategori dari encoder di dalam Pipeline, jika ada."""
    found = {}

    def walk(obj, columns=None):
        if hasattr(obj, "transformers_"):
            for _, transformer, cols in obj.transformers_:
                if not isinstance(transformer, str):
                    walk(transformer, cols)
        elif hasattr(obj, "steps"):
            for _, step in obj.steps:
                walk(step, columns)
        elif hasattr(obj, "categories_") and columns is not None:
            for column, categories in zip(columns, obj.categories_):
                found[column] = list(categories)

    walk(model)
    return found


def churn_index(classes):
    """Cari posisi kelas 'Churn' pada model.classes_."""
    for i, label in enumerate(classes):
        if str(label).strip().lower() in {"1", "1.0", "yes", "true", "churn", "ya"}:
            return i
    raise ValueError(f"Label kelas Churn tidak dikenali: {list(classes)}")


st.title("📊 Prediksi Customer Churn")
st.write(
    "Masukkan data pelanggan untuk memperkirakan apakah pelanggan berpotensi "
    "berhenti berlangganan (**Churn**) atau tetap bertahan (**Tidak Churn**)."
)

try:
    model, scaler, encoders, features = parse_artifact(load_artifact(MODEL_PATH))
    if features is None:
        raise ValueError("Nama fitur tidak tersimpan di dalam file model.")
    features = [str(f) for f in features]
    positive = churn_index(model.classes_)
    categories = pipeline_categories(model)
    for name, encoder in encoders.items():
        if hasattr(encoder, "classes_"):
            categories[name] = list(encoder.classes_)
except Exception as error:
    st.error(f"Gagal memuat model: {error}")
    st.stop()

with st.expander("ℹ️ Informasi model"):
    st.write(f"Jenis model: `{type(model).__name__}`")
    st.write("Urutan fitur:", features)

with st.form("input_form"):
    st.subheader("Data Pelanggan")
    st.caption("Untuk kolom berkode 0/1, isi 1 jika Ya dan 0 jika Tidak.")
    columns = st.columns(3)
    values = {}
    for i, name in enumerate(features):
        with columns[i % 3]:
            label = name.replace("_", " ")
            if name in categories:
                values[name] = st.selectbox(label, categories[name], key=name)
            else:
                values[name] = st.number_input(label, value=0.0, step=1.0, key=name)
    submitted = st.form_submit_button("🔍 Prediksi", type="primary")

if submitted:
    try:
        data = pd.DataFrame([values], columns=features)
        for name, encoder in encoders.items():
            if name in data.columns:
                data[name] = encoder.transform(data[name])

        if scaler is not None:
            scaled = list(getattr(scaler, "feature_names_in_", features))
            data = data.astype({name: float for name in scaled})
            data[scaled] = scaler.transform(data[scaled])

        model_input = data if hasattr(model, "feature_names_in_") else data.to_numpy()
        probability = float(model.predict_proba(model_input)[0][positive])
        prediction = model.predict(model_input)[0]

        st.subheader("Hasil Prediksi")
        if prediction == model.classes_[positive]:
            st.error("⚠️ **CHURN**: pelanggan berpotensi berhenti berlangganan.")
        else:
            st.success("✅ **TIDAK CHURN**: pelanggan diperkirakan bertahan.")

        left, right = st.columns(2)
        left.metric("Probabilitas Churn", f"{probability:.2%}")
        right.metric("Probabilitas Tidak Churn", f"{1 - probability:.2%}")
        st.progress(min(max(probability, 0.0), 1.0))
    except Exception as error:
        st.error(f"Prediksi gagal: {error}")