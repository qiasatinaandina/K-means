import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="K-Means Clustering Iris", layout="centered")
st.title("Prediksi Cluster Bunga Iris (K-Means)")
st.caption("Catatan: hasil berupa nomor cluster (0, 1, 2), bukan label spesies bunga.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FITUR = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


@st.cache_resource
def load_artifacts():
    scaler_path = os.path.join(BASE_DIR, "minmax_scaler.joblib")
    model_path = os.path.join(BASE_DIR, "kmeans_iris_model.joblib")
    scaler = joblib.load(scaler_path)
    model = joblib.load(model_path)
    return scaler, model


try:
    scaler, model = load_artifacts()
except FileNotFoundError as exc:
    st.error(
        f"File artefak tidak ditemukan: {exc}. Pastikan `minmax_scaler.joblib` "
        f"dan `kmeans_iris_model.joblib` ada di folder `{BASE_DIR}`."
    )
    st.stop()

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input("SepalLengthCm", min_value=0.0, max_value=15.0, value=5.1, step=0.1)
    sepal_width = st.number_input("SepalWidthCm", min_value=0.0, max_value=15.0, value=3.5, step=0.1)
with col2:
    petal_length = st.number_input("PetalLengthCm", min_value=0.0, max_value=15.0, value=1.4, step=0.1)
    petal_width = st.number_input("PetalWidthCm", min_value=0.0, max_value=15.0, value=0.2, step=0.1)

if st.button("Prediksi Cluster"):
    raw_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    scaled_data = scaler.transform(raw_data)
    cluster_pred = int(model.predict(scaled_data)[0])

    st.success(f"Data tersebut masuk ke **Cluster {cluster_pred}**")

    df_scaled = pd.DataFrame(scaled_data, columns=FITUR)
    st.write("Nilai setelah MinMaxScaler (0–1):")
    st.dataframe(df_scaled, use_container_width=True)