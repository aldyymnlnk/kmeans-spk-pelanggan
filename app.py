import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="SPK K-Means Pelanggan", layout="wide")

st.title("📊 Sistem Pendukung Keputusan")
st.subheader("Analisis Pengelompokan Pelanggan Menggunakan Metode K-Means")

# Load model
kmeans = pickle.load(open("model_kmeans.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Upload dataset
uploaded_file = st.file_uploader("Upload dataset pelanggan (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file, sep=None, engine="python")
    df.columns = df.columns.str.strip()

    st.write("📄 Data Awal")
    st.dataframe(df.head())

    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    st.write("📌 Kolom Numerik yang Digunakan:")
    st.write(numeric_cols)

    data = df[numeric_cols].fillna(0)
    scaled_data = scaler.transform(data)

    clusters = kmeans.predict(scaled_data)
    df["Cluster"] = clusters

    st.write("📊 Hasil Pengelompokan")
    st.dataframe(df.head())

    st.write("📌 Jumlah Pelanggan per Cluster")
    st.bar_chart(df["Cluster"].value_counts())
