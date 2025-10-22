import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 1. Baca dataset
data = pd.read_csv("mata_kuliah.csv")

# 2. Ambil fitur numerik
X = data[["Teori","Praktikum","Pemrograman","Matematika","Diskusi"]]

# 3. Normalisasi data (supaya semua fitur setara skala)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Tentukan jumlah cluster (misalnya 3)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
data["Cluster"] = kmeans.fit_predict(X_scaled)

# 5. Tampilkan hasil clustering
print("=== Hasil Pengelompokan Mata Kuliah ===")
print(data[["Mata_Kuliah","Cluster"]])

# 6. Visualisasi (PCA untuk reduksi dimensi ke 2D)
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=data["Cluster"], cmap="viridis", s=100)
for i, txt in enumerate(data["Mata_Kuliah"]):
    plt.annotate(txt, (X_pca[i,0]+0.02, X_pca[i,1]+0.02), fontsize=8)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Clustering Mata Kuliah (KMeans)")
plt.show()
