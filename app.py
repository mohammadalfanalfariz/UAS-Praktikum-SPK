from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import numpy as np


def fix_imputer(imputer):
    if not hasattr(imputer, "_fill_dtype"):
        if hasattr(imputer, "statistics_") and imputer.statistics_ is not None:
            imputer._fill_dtype = imputer.statistics_.dtype
        else:
            imputer._fill_dtype = np.float64
    return imputer

@st.cache_resource
def load_models():
    model_rf = joblib.load(MODEL_DIR / "random_forest.pkl")
    model_kmeans = joblib.load(MODEL_DIR / "kmeans.pkl")
    imputer_kmeans = fix_imputer(joblib.load(MODEL_DIR / "imputer_kmeans.pkl"))
    scaler_kmeans = joblib.load(MODEL_DIR / "scaler_kmeans.pkl")
    cbr_bundle = joblib.load(MODEL_DIR / "cbr.pkl")
    if "imputer" in cbr_bundle:
        cbr_bundle["imputer"] = fix_imputer(cbr_bundle["imputer"])

    # Jika model_rf berupa Pipeline dan punya step 'imputer'
    if hasattr(model_rf, "named_steps") and "imputer" in model_rf.named_steps:
        fix_imputer(model_rf.named_steps["imputer"])

    return model_rf, model_kmeans, imputer_kmeans, scaler_kmeans, cbr_bundle

st.set_page_config(
    page_title="SPK Analisis Kualitas Air",
    page_icon="💧",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model_spk_air"


@st.cache_resource
def load_models():
    model_rf = joblib.load(MODEL_DIR / "random_forest.pkl")
    model_kmeans = joblib.load(MODEL_DIR / "kmeans.pkl")
    imputer_kmeans = joblib.load(MODEL_DIR / "imputer_kmeans.pkl")
    scaler_kmeans = joblib.load(MODEL_DIR / "scaler_kmeans.pkl")
    cbr_bundle = joblib.load(MODEL_DIR / "cbr.pkl")
    return model_rf, model_kmeans, imputer_kmeans, scaler_kmeans, cbr_bundle


model_rf, model_kmeans, imputer_kmeans, scaler_kmeans, cbr_bundle = load_models()

imputer_cbr = cbr_bundle["imputer"]
scaler_cbr = cbr_bundle["scaler"]
model_cbr = cbr_bundle["neighbors"]
X_train = cbr_bundle["X_train"]
y_train = cbr_bundle["y_train"]


def prediksi_cbr(data_baru: pd.DataFrame) -> int:
    data_imputed = imputer_cbr.transform(data_baru)
    data_scaled = scaler_cbr.transform(data_imputed)

    jarak, indeks = model_cbr.kneighbors(data_scaled)
    label_tetangga = y_train.iloc[indeks[0]].values
    bobot = 1 / (jarak[0] + 1e-10)

    skor = {}
    for label, weight in zip(label_tetangga, bobot):
        skor[label] = skor.get(label, 0) + weight

    return int(max(skor, key=skor.get))


def tampilkan_kasus_terdekat(data_baru: pd.DataFrame) -> pd.DataFrame:
    data_imputed = imputer_cbr.transform(data_baru)
    data_scaled = scaler_cbr.transform(data_imputed)

    jarak, indeks = model_cbr.kneighbors(data_scaled)
    hasil_kasus = X_train.iloc[indeks[0]].copy()
    hasil_kasus["Potability"] = y_train.iloc[indeks[0]].values
    hasil_kasus["Jarak Kemiripan"] = jarak[0]
    hasil_kasus["Keterangan"] = hasil_kasus["Potability"].map({
        0: "Tidak layak menurut label dataset",
        1: "Layak menurut label dataset"
    })
    return hasil_kasus


def analisis_kualitas_air(data_baru: pd.DataFrame) -> dict:
    hasil_rf = int(model_rf.predict(data_baru)[0])
    probabilitas = model_rf.predict_proba(data_baru)[0]
    hasil_cbr = prediksi_cbr(data_baru)

    data_imputed = imputer_kmeans.transform(data_baru)
    data_scaled = scaler_kmeans.transform(data_imputed)
    hasil_cluster = int(model_kmeans.predict(data_scaled)[0])

    return {
        "Random Forest": hasil_rf,
        "CBR": hasil_cbr,
        "Cluster K-Means": hasil_cluster,
        "Probabilitas Kelas 0": float(probabilitas[0]),
        "Probabilitas Kelas 1": float(probabilitas[1]),
    }


st.title("💧 Sistem Pendukung Keputusan (SPK) Analisis Kualitas Air")
st.caption("Random Forest, Case-Based Reasoning (CBR), dan K-Means")

col1, col2, col3 = st.columns(3)

with col1:
    ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0, step=0.1)
    hardness = st.number_input("Hardness", min_value=0.0, value=200.0, step=1.0)
    solids = st.number_input("Solids", min_value=0.0, value=20000.0, step=100.0)

with col2:
    chloramines = st.number_input("Chloramines", min_value=0.0, value=7.0, step=0.1)
    sulfate = st.number_input("Sulfate", min_value=0.0, value=350.0, step=1.0)
    conductivity = st.number_input("Conductivity", min_value=0.0, value=400.0, step=1.0)

with col3:
    organic_carbon = st.number_input("Organic Carbon", min_value=0.0, value=10.0, step=0.5)
    trihalomethanes = st.number_input("Trihalomethanes", min_value=0.0, value=70.0, step=1.0)
    turbidity = st.number_input("Turbidity", min_value=0.0, value=4.0, step=0.1)

if st.button("Analisis Kualitas Air", type="primary"):
    data_baru = pd.DataFrame([{
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalomethanes,
        "Turbidity": turbidity,
    }])

    hasil = analisis_kualitas_air(data_baru)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Random Forest", "Layak (1)" if hasil["Random Forest"] == 1 else "Tidak Layak (0)")
    m2.metric("CBR (k=5)", "Layak (1)" if hasil["CBR"] == 1 else "Tidak Layak (0)")
    m3.metric("Cluster K-Means", f"Cluster {hasil['Cluster K-Means']}")

    st.write(
        f"**Probabilitas Random Forest:** Tidak Layak (0): `{hasil['Probabilitas Kelas 0']*100:.2f}%` | "
        f"Layak (1): `{hasil['Probabilitas Kelas 1']*100:.2f}%`"
    )

    st.subheader("5 Kasus Terdekat (CBR)")
    st.dataframe(tampilkan_kasus_terdekat(data_baru), use_container_width=True)

    