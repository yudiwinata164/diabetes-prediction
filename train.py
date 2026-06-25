import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =====================================
# LOAD DATASET
# =====================================
df = pd.read_csv('dataset/diabetes.csv')

print("Informasi Dataset")
print(df.info())

print("\nMissing Value")
print(df.isnull().sum())

print("\nStatistik Dataset")
print(df.describe())

# =====================================
# MENANGANI MISSING VALUE
# Nilai 0 dianggap missing
# =====================================
cols = [
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI'
]

medians = {}

for col in cols:
    median = df[col].median()
    medians[col] = median
    df[col] = df[col].replace(0, median)

# =====================================
# FEATURE DAN TARGET
# =====================================
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# =====================================
# SPLIT DATA
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================
# STANDARDISASI
# =====================================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================================
# HYPERPARAMETER TUNING
# =====================================
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10]
}

grid = GridSearchCV(
    estimator=RandomForestClassifier(
        random_state=42
    ),
    param_grid=param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

print("\nMelakukan Training...")
grid.fit(X_train, y_train)

model = grid.best_estimator_

print("\nParameter Terbaik")
print(grid.best_params_)

# =====================================
# EVALUASI
# =====================================
pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)
f1 = f1_score(y_test, pred)

print("\n===== HASIL EVALUASI =====")
print("Accuracy :", round(acc, 4))
print("F1 Score :", round(f1, 4))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, pred))

print("\nClassification Report")
print(classification_report(y_test, pred))

# =====================================
# SIMPAN MODEL
# =====================================
joblib.dump(model, 'model/diabetes_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(medians, 'model/medians.pkl')

print("\nModel berhasil disimpan.")