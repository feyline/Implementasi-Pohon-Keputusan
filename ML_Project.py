import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from pathlib import Path

# Baca dataset Titanic
csv_path = Path("train_and_test2.csv")
if not csv_path.exists():
    raise FileNotFoundError(f"CSV file not found: {csv_path.resolve()}")

df = pd.read_csv(csv_path)

print("Data Sample:")
print(df.head())

# Cek missing values
print("\nMissing values per kolom:")
print(df.isnull().sum())

# Pra-pemrosesan
# Drop kolom yang tidak penting
drop_cols = ['Cabin', 'Name', 'Ticket']
df = df.drop(columns=drop_cols, errors='ignore')

# Isi nilai kosong Age dengan median, Embarked dengan modus
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Ubah variabel kategorikal menjadi numerik (encoding)
cols_to_encode = [c for c in ('Sex', 'Embarked') if c in df.columns]
if cols_to_encode:
    df = pd.get_dummies(df, columns=cols_to_encode, drop_first=True)
else:
    print("Warning: tidak ditemukan kolom 'Sex' atau 'Embarked' untuk di-encode.")

# Pisahkan fitur dan target
X = df.drop('Survived', axis=1)
y = df['Survived']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train shape:", X_train.shape)
print("Test shape :", X_test.shape)

# Model Decision Tree
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X_train, y_train)

# Prediksi Decision Tree
y_pred_dt = dt.predict(X_test)

# Evaluasi Decision Tree
acc_dt = accuracy_score(y_test, y_pred_dt)
print(f"\n# Akurasi Decision Tree: {acc_dt:.3f}")
print("\nClassification Report (Decision Tree):")
print(classification_report(y_test, y_pred_dt))

# Visualisasi Decision Tree
plt.figure(figsize=(16, 8))
plot_tree(
    dt,
    feature_names=X.columns,
    class_names=["Not Survived", "Survived"],
    filled=True,
    rounded=True,
    fontsize=8
)
plt.title("Decision Tree - Titanic Survival")
plt.show()

# Hyperparameter Tuning (Grid Search untuk Decision Tree)
param_grid = {
    'max_depth': [3, 4, 5],
    'min_samples_split': [2, 4, 6],
    'min_samples_leaf': [1, 2, 3]
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy'
)

grid_search.fit(X_train, y_train)

print(f"\nBest Parameters (Grid Search DT): {grid_search.best_params_}")
print(f"Best Cross-Validation Accuracy (Grid Search DT): {round(grid_search.best_score_, 3)}")

best_dt = grid_search.best_estimator_

# Random Forest Classifier (rf)
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)

print(f"\nRandom Forest Accuracy: {acc_rf:.3f}")
print("\nClassification Report (Random Forest):")
print(classification_report(y_test, y_pred_rf))

# Penghitungan Feature Importance dari dua model
fi = pd.DataFrame(
    {'Feature': X.columns,
     'DecisionTree_Importance': dt.feature_importances_,
     'RandomForest_Importance': rf.feature_importances_}
).sort_values(by='RandomForest_Importance', ascending=False)

print("\nFeature Importance:")
print(fi)
print("Data Sample (after preprocessing):")
print(df.head())

# Visualisasi Feature Importance
plt.figure(figsize=(10, 5))
fi.plot.bar(x='Feature', y=['DecisionTree_Importance', 'RandomForest_Importance'], rot=45,
            color=['#9370DB', '#2E8B57'])
plt.title('Feature Importance Comparison (Decision Tree vs Random Forest)', fontsize=13, color='blue')
plt.ylabel('Importance')
plt.tight_layout()
plt.show()

# Evaluasi Overfitting dan Rekomendasi Model
# Hitung akurasi pada data training
train_acc_dt = dt.score(X_train, y_train)
test_acc_dt = acc_dt

train_acc_rf = rf.score(X_train, y_train)
test_acc_rf = acc_rf

print(f"\nDecision Tree - Train Accuracy: {train_acc_dt:.3f}, Test Accuracy: {test_acc_dt:.3f}")
print(f"Random Forest - Train Accuracy: {train_acc_rf:.3f}, Test Accuracy: {test_acc_rf:.3f}")

# Cek Overfitting pada Decision Tree
if train_acc_dt - test_acc_dt > 0.1:
    print("\nDecision Tree menunjukkan tanda overfitting.")
else:
    print("\nDecision Tree generalisasi dengan baik.")

# Rekomendasi Model
if acc_rf > acc_dt:
    print(f"\n Rekomendasi: Gunakan **Random Forest** karena akurasinya lebih tinggi dan lebih stabil.")
else:
    print(f"\n Rekomendasi: Gunakan **Decision Tree** karena lebih sederhana dan mudah diinterpretasi.")