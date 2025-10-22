# Import library
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Baca dataset
data = pd.read_csv("D:\Machine_Learning\data_mahasiswa.csv")


# 2. Pisahkan fitur dan label
X = data[["Kehadiran", "Nilai_Tugas", "Nilai_UTS", "Nilai_UAS"]]
y = data["Lulus"]

# Encode label (Lulus/Tidak -> 1/0)
le = LabelEncoder()
y = le.fit_transform(y)

# 3. Split data train & test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 4. Model Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

print("=== Decision Tree ===")
print("Akurasi:", accuracy_score(y_test, dt_pred))
print(classification_report(y_test, dt_pred, target_names=le.classes_))

# 5. Model Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

print("\n=== Random Forest ===")
print("Akurasi:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred, target_names=le.classes_))
