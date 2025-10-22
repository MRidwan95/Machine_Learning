import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load data
df = pd.read_csv("kelulusan_mahasiswa.csv")
print(df.info())
print(df.head())

# 2. Cek missing value
print(df.isnull().sum())

# 3. Clean data
df = df.drop_duplicates()

# 4.VISUALISASI DATA

# Boxplot IPK
sns.boxplot(x=df['IPK'])
plt.title("Boxplot IPK Mahasiswa")
plt.show()

# Histogram IPK
sns.histplot(df['IPK'], bins=10, kde=True)
plt.title("Distribusi IPK Mahasiswa")
plt.xlabel("IPK")
plt.ylabel("Frekuensi")
plt.show()

# Scatterplot IPK vs Waktu Belajar
sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus')
plt.title("Hubungan IPK dan Jam Belajar terhadap Kelulusan")
plt.show()

# Heatmap Korelasi
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Heatmap Korelasi antar Fitur")
plt.show()

# 5. Feature Engineering

df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14
df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']
df.to_csv("processed_kelulusan.csv", index=False)

# 6. Split Data
from sklearn.model_selection import train_test_split

X = df.drop('Lulus', axis=1)
y = df['Lulus']

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

print(X_train.shape, X_val.shape, X_test.shape)
