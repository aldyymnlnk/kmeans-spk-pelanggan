import pandas as pd
import pickle
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Baca dataset (auto detect separator)
df = pd.read_csv("customer_shopping_data.csv", sep=None, engine="python")

# Bersihkan nama kolom
df.columns = df.columns.str.strip()

# Ambil kolom numerik saja
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

print("Kolom numerik yang digunakan:", numeric_cols)


data = df[numeric_cols].fillna(0)

# Normalisasi
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# K-Means
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(scaled_data)



# Simpan model
pickle.dump(kmeans, open("model_kmeans.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print(" Model K-Means berhasil dibuat dan disimpan")