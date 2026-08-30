# ==========================================
# Liver Patient Prediction - Logistic Regression
# ==========================================

# 1. Import libraries
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

# ------------------------------------------
# 2. Load dataset
# ------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(BASE_DIR, "data", "liver_data.csv"))

# ------------------------------------------
# 3. Basic inspection
# ------------------------------------------
print("First 5 rows:")
print(df.head())

print("\nDataset info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# ------------------------------------------
# 4. Clean the data
# ------------------------------------------
# Drop exact duplicate records
df = df.drop_duplicates()

# Fill missing numeric values with median
df = df.fillna(df.median(numeric_only=True))

# ------------------------------------------
# 5. Handle categorical data
# ------------------------------------------
# Convert Male/Female to numbers
le = LabelEncoder()

df["gender"] = le.fit_transform(df["gender"])

# Female = 0
# Male = 1

# ------------------------------------------
# 6. Define features and target
# ------------------------------------------
X = df.drop("is_patient", axis=1)
y = df["is_patient"]

# Convert:
# 1 -> patient
# 2 -> not patient

y = y.map({
    1: 1,
    2: 0
})

# ------------------------------------------
# 7. Split dataset
# ------------------------------------------
# Stratify so the ~70/30 patient / not-patient ratio is preserved
# in both the train and test splits.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------------------------
# 8. Train Logistic Regression model
# ------------------------------------------
# The dataset is imbalanced (~70% patient / 30% not-patient), and
# features live on very different scales (e.g. ag_ratio vs sgot), so
# the model is wrapped in a pipeline that scales features and searches
# for a scaler / class_weight / regularization strength that best
# separates the two classes, rather than one biased toward the
# majority class. RobustScaler is included alongside StandardScaler
# because a few features (e.g. tot_bilirubin, ag_ratio) have extreme
# outliers that are real jaundice/liver-damage readings, not noise -
# cross-validation picks whichever scaler generalizes better instead
# of discarding those rows outright.
#
# SMOTE (synthetic oversampling of the minority class) is offered as
# an alternative to class_weight for handling the imbalance, using
# imblearn's Pipeline so it's only ever applied to the training folds
# during cross-validation, never to the held-out validation fold or
# the test set. The grid below lets cross-validation pick whichever
# imbalance strategy actually generalizes better rather than assuming
# either one is superior up front.
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("resample", "passthrough"),
    ("clf", LogisticRegression(max_iter=1000, random_state=42))
])

param_grid = [
    {
        "scaler": [StandardScaler(), RobustScaler()],
        "resample": ["passthrough"],
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__class_weight": [None, "balanced", {0: 1.3, 1: 1}, {0: 1.6, 1: 1}, {0: 2, 1: 1}],
    },
    {
        "scaler": [StandardScaler(), RobustScaler()],
        "resample": [SMOTE(random_state=42, k_neighbors=3), SMOTE(random_state=42, k_neighbors=5)],
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__class_weight": [None, "balanced"],
    },
]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

search = GridSearchCV(
    pipeline,
    param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)

search.fit(X_train, y_train)

print("\nBest cross-validated params:", search.best_params_)
print("Best cross-validated f1_macro:", search.best_score_)

model = search.best_estimator_

# ------------------------------------------
# 9. Predictions
# ------------------------------------------
y_pred = model.predict(X_test)

# ------------------------------------------
# 10. Evaluation
# ------------------------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ------------------------------------------
# 11. Feature importance
# ------------------------------------------
# For a linear model on standardized features, the coefficient
# magnitude is the feature's effect on the prediction. frontend.py
# reuses this same logic (scaler.transform then clf.coef_) at
# inference time to explain which of a specific patient's values
# pushed the prediction toward/away from "liver patient".
coefficients = model.named_steps["clf"].coef_[0]
print("\nFeature importance (standardized logistic regression coefficients):")
for name, coef in sorted(zip(X.columns, coefficients), key=lambda t: -abs(t[1])):
    print(f"  {name:20s} {coef:+.4f}")

# ------------------------------------------
# 12. Save model as .pkl file
# ------------------------------------------
# Create model folder if not exists
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# Save the full pipeline (scaler + classifier) so inference code
# doesn't need to replicate the scaling step separately.
MODEL_PATH = os.path.join(MODEL_DIR, "liver_model.pkl")
joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print("Path:", MODEL_PATH)
