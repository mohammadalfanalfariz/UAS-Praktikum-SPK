import os
from pathlib import Path
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "water_potability.csv")

data = df.drop_duplicates().dropna(subset=["Potability"])
X = data.drop("Potability", axis=1)
y = data["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 1. Random Forest
model_rf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced"
    )),
])
model_rf.fit(X_train, y_train)

# 2. K-Means (k=2)
imputer_kmeans = SimpleImputer(strategy="median")
scaler_kmeans = StandardScaler()
X_scaled = scaler_kmeans.fit_transform(imputer_kmeans.fit_transform(X))

model_kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
model_kmeans.fit(X_scaled)

# 3. CBR
imputer_cbr = SimpleImputer(strategy="median")
scaler_cbr = StandardScaler()
X_train_scaled = scaler_cbr.fit_transform(imputer_cbr.fit_transform(X_train))

model_cbr = NearestNeighbors(n_neighbors=5, metric="euclidean")
model_cbr.fit(X_train_scaled)

out_dir = BASE_DIR / "model_spk_air"
os.makedirs(out_dir, exist_ok=True)

joblib.dump(model_rf, out_dir / "random_forest.pkl")
joblib.dump(model_kmeans, out_dir / "kmeans.pkl")
joblib.dump(imputer_kmeans, out_dir / "imputer_kmeans.pkl")
joblib.dump(scaler_kmeans, out_dir / "scaler_kmeans.pkl")
joblib.dump({
    "imputer": imputer_cbr,
    "scaler": scaler_cbr,
    "neighbors": model_cbr,
    "X_train": X_train,
    "y_train": y_train,
}, out_dir / "cbr.pkl")

print("Berhasil membuat ulang semua file .pkl di:", out_dir)